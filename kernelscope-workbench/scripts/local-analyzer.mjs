import {singlePipelineStep} from "./pipeline-step.mjs";
import { readFile, readdir, stat } from "node:fs/promises";
import { basename, dirname, join } from "node:path";

export const PARALLEL_KEYS = ["dp", "pp", "tp", "pcp", "dcp", "cp", "ep", "sp"];
const SCHEDULER_RE = /^((allgather|reduce_scatter|allreduce|alltoallv|broadcast|send|receive)AicpuKernel|HcclLaunchAicpuKernel)$/i;
const SUPER_KERNEL_RE = /(?:start|end)_static_kernel_([A-Za-z0-9_]+?)_[0-9a-f]{32,}/g;

function normalizeEventType(rawType, rawName) {
  const typ = String(rawType || rawName || "").trim();
  if (typ === "SuperKernel" && rawName) {
    const subs = [];
    for (const m of String(rawName).matchAll(SUPER_KERNEL_RE)) {
      if (m[1] && (!subs.length || subs[subs.length - 1] !== m[1])) subs.push(m[1]);
    }
    if (subs.length) return `SuperKernel[${subs.slice(0, 4).join("+")}]`;
  }
  return typ;
}

function parseCsvRow(csv, startPos) {
  const cells = [];
  const len = csv.length;
  let p = startPos;
  while (p < len) {
    if (csv.charCodeAt(p) === 34) {
      let q = p + 1;
      let hasEscaped = false;
      while (q < len) {
        if (csv.charCodeAt(q) === 34) {
          if (q + 1 < len && csv.charCodeAt(q + 1) === 34) {
            hasEscaped = true;
            q += 2;
            continue;
          }
          break;
        }
        q++;
      }
      const raw = csv.slice(p + 1, q);
      cells.push(hasEscaped ? raw.replace(/""/g, '"') : raw);
      p = q + 1;
      while (p < len && csv.charCodeAt(p) !== 44 && csv.charCodeAt(p) !== 10 && csv.charCodeAt(p) !== 13) p++;
    } else {
      let q = p;
      while (q < len) {
        const ch = csv.charCodeAt(q);
        if (ch === 44 || ch === 10 || ch === 13) break;
        q++;
      }
      cells.push(csv.slice(p, q));
      p = q;
    }
    if (p >= len) break;
    const sep = csv.charCodeAt(p);
    if (sep === 44) {
      p++;
      if (p === len) cells.push("");
    } else {
      if (sep === 13 && p + 1 < len && csv.charCodeAt(p + 1) === 10) p += 2;
      else p += 1;
      break;
    }
  }
  return { cells, nextPos: p };
}

function normKey(v) {
  return String(v ?? "").trim().toLowerCase().replace(/μ|µ/g, "u").replace(/[\s_()\[\]-]/g, "");
}

function parseNs(raw, unit) {
  const s = String(raw ?? "").trim();
  if (!s) return null;
  if (unit === "ns") return /^\d+$/.test(s) ? BigInt(s) : null;
  const dot = s.indexOf(".");
  const whole = dot < 0 ? s : s.slice(0, dot);
  const frac = dot < 0 ? "" : s.slice(dot + 1);
  if (!whole || !/^\d+$/.test(whole) || (frac && !/^\d+$/.test(frac))) return null;
  const padded = frac.padEnd(4, "0");
  return BigInt(whole) * 1000n + BigInt(padded.slice(0, 3)) + (padded.charCodeAt(3) >= 53 ? 1n : 0n);
}

function medianNum(values) {
  if (!values.length) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

function cosineSim(a, b) {
  if (!a.size || !b.size) return 0;
  let dot = 0, na = 0, nb = 0;
  for (const [k, va] of a) {
    na += va * va;
    const vb = b.get(k);
    if (vb !== undefined) dot += va * vb;
  }
  for (const vb of b.values()) nb += vb * vb;
  return na > 0 && nb > 0 ? dot / Math.sqrt(na * nb) : 0;
}

// Fast local CSV scan + optional steady-window CSV extraction for >200MB files
export function scanAndMaybeTrimCsv(rawBytes, phase = "P", { forceTrim = false, trimThresholdBytes = 200 * 1024 * 1024, preferredOrdinal } = {}) {
  const csv = new TextDecoder("utf-8").decode(rawBytes);
  const firstRow = parseCsvRow(csv, 0);
  const headerSlice = csv.slice(0, firstRow.nextPos).replace(/[\r\n]+$/, "");
  const cols = firstRow.cells.map(c => c.trim());
  const idxMap = new Map(cols.map((n, i) => [normKey(n), i]));
  const col = (...names) => names.map(n => idxMap.get(normKey(n))).find(v => v !== undefined) ?? -1;

  const startCol = col("Start Time(us)", "Start Time(ns)");
  const durCol = col("Duration(us)", "Duration(ns)");
  const typeCol = col("Type", "Op Type");
  const nameCol = col("Name", "Op Name");
  const streamCol = col("Stream ID");
  if (startCol < 0 || durCol < 0 || (typeCol < 0 && nameCol < 0)) {
    return { uploadBytes: rawBytes, trimmed: false, cycles: [], totalEvents: 0 };
  }
  const startUnit = normKey(cols[startCol]).endsWith("ns") ? "ns" : "us";
  const durUnit = normKey(cols[durCol]).endsWith("ns") ? "ns" : "us";
  const maxCol = Math.max(startCol, durCol, typeCol, nameCol, streamCol);

  let events = [];
  let pos = firstRow.nextPos;
  while (pos < csv.length) {
    const lineStart = pos;
    // Fast scan up to maxCol
    let p = pos, c = 0;
    let sVal = "", dVal = "", tVal = "", nVal = "", stVal = "";
    while (p < csv.length) {
      let val = "";
      if (csv.charCodeAt(p) === 34) {
        let q = p + 1;
        while (q < csv.length) {
          if (csv.charCodeAt(q) === 34) {
            if (q + 1 < csv.length && csv.charCodeAt(q + 1) === 34) { q += 2; continue; }
            break;
          }
          q++;
        }
        if (c <= maxCol) val = csv.slice(p + 1, q);
        p = q + 1;
        while (p < csv.length && csv.charCodeAt(p) !== 44 && csv.charCodeAt(p) !== 10 && csv.charCodeAt(p) !== 13) p++;
      } else {
        let q = p;
        while (q < csv.length) {
          const ch = csv.charCodeAt(q);
          if (ch === 44 || ch === 10 || ch === 13) break;
          q++;
        }
        if (c <= maxCol) val = csv.slice(p, q);
        p = q;
      }
      if (c === startCol) sVal = val;
      else if (c === durCol) dVal = val;
      else if (c === typeCol) tVal = val;
      else if (c === nameCol) nVal = val;
      else if (c === streamCol) stVal = val;

      if (p >= csv.length) break;
      const sep = csv.charCodeAt(p);
      if (sep === 44) {
        c++;
        p++;
        if (c > maxCol) {
          let inQ = false;
          while (p < csv.length) {
            const ch = csv.charCodeAt(p);
            if (ch === 34) inQ = !inQ;
            else if (!inQ && (ch === 10 || ch === 13)) {
              p += (ch === 13 && p + 1 < csv.length && csv.charCodeAt(p + 1) === 10) ? 2 : 1;
              break;
            }
            p++;
          }
          break;
        }
      } else {
        p += (sep === 13 && p + 1 < csv.length && csv.charCodeAt(p + 1) === 10) ? 2 : 1;
        break;
      }
    }
    const lineEnd = p;
    pos = p;
    const typ = normalizeEventType(tVal, nVal);
    const start = parseNs(sVal, startUnit);
    const dur = parseNs(dVal, durUnit);
    if (!typ || start === null || dur === null) continue;
    if (!SCHEDULER_RE.test(typ)) {
      events.push({ start, end: start + dur, type: typ, stream: stVal.trim(), lineStart, lineEnd });
    }
  }

  if (events.length < 40) {
    return { uploadBytes: rawBytes, trimmed: false, cycles: [], totalEvents: events.length };
  }
  const hasNaHcom =
    events.some(e => /^hcom_/i.test(e.type) && (!e.stream || /^n\/a$/i.test(e.stream))) &&
    events.some(e => /^hcom_/i.test(e.type) && Boolean(e.stream) && !/^n\/a$/i.test(e.stream));
  if (hasNaHcom) events = events.filter(e => !(/^hcom_/i.test(e.type) && e.stream && !/^n\/a$/i.test(e.stream)));
  events.sort((a, b) => (a.start < b.start ? -1 : a.start > b.start ? 1 : 0));
  if (phase === "P" && singlePipelineStep(events)) {
    return { uploadBytes: rawBytes, trimmed: false, cycles: [], totalEvents: events.length };
  }
  const traceHi = events.reduce((m, e) => (e.end > m ? e.end : m), events[0].end);

  // Group signatures by (stream|type)
  const sigMap = new Map();
  for (const e of events) {
    const k = `${e.stream}|${e.type}`;
    let arr = sigMap.get(k);
    if (!arr) { arr = []; sigMap.set(k, arr); }
    if (!arr.length || e.start > arr[arr.length - 1].start) arr.push(e);
  }
  const byCount = new Map();
  for (const [k, arr] of sigMap) {
    const K = arr.length;
    if (K < 2 || K > 256 || events.length / K < 18) continue;
    let b = byCount.get(K);
    if (!b) { b = []; byCount.set(K, b); }
    b.push({ key: k, type: arr[0].type, events: arr });
  }

  const lb = target => {
    let lo = 0, hi = events.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (events[mid].start < target) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  };

  let best = null;
  for (const [, bucket] of [...byCount.entries()].sort((a, b) => a[0] - b[0])) {
    const consensus = new Set(bucket.map(x => x.type)).size;
    bucket.sort((a, b) => (a.events[0].start < b.events[0].start ? -1 : 1));
    for (const cand of bucket.slice(0, 3)) {
      const anchors = cand.events;
      const ivs = [];
      for (let m = 0; m < anchors.length - 1; m++) {
        const i0 = lb(anchors[m].start), i1 = lb(anchors[m + 1].start);
        const hist = new Map();
        let maxF = 0;
        for (let i = i0; i < i1; i++) {
          const n = (hist.get(events[i].type) ?? 0) + 1;
          hist.set(events[i].type, n);
          if (n > maxF) maxF = n;
        }
        ivs.push({ start: anchors[m].start, end: anchors[m + 1].start, count: i1 - i0, hist, maxF });
      }
      if (!ivs.length) continue;
      const medSem = medianNum(ivs.map(x => x.count));
      if (medSem < 18 || lb(anchors[0].start) > medSem * 0.8) continue;
      const modal = ivs[Math.floor(ivs.length / 2)].hist;
      const sims = [];
      for (let m = 0; m < ivs.length - 1; m++) sims.push(cosineSim(ivs[m].hist, ivs[m + 1].hist));
      const medSim = sims.length ? medianNum(sims) : 1;
      if (medSim < (anchors.length === 2 ? 0.95 : 0.86)) continue;

      const tail0 = lb(anchors[anchors.length - 1].start);
      const tailN = events.length - tail0;
      if (tailN >= Math.max(8, medSem * 0.25) && tailN <= medSem * 1.45) {
        const th = new Map();
        let tf = 0;
        for (let i = tail0; i < events.length; i++) {
          const n = (th.get(events[i].type) ?? 0) + 1;
          th.set(events[i].type, n);
          if (n > tf) tf = n;
        }
        if (cosineSim(th, modal) >= 0.72) {
          ivs.push({ start: anchors[anchors.length - 1].start, end: traceHi, count: tailN, hist: th, maxF: tf });
        }
      }
      const cov = ivs.reduce((s, x) => s + x.count, 0) / events.length;
      const nonTail = ivs.slice(0, Math.max(1, ivs.length - 1));
      const reg = nonTail.filter(x => x.count >= medSem * 0.5).length / nonTail.length;
      if (cov < 0.52 || reg < 0.9) continue;
      const mult = medianNum(nonTail.map(x => x.maxF));
      const score = Math.pow(cov, 1.5) * Math.pow(medSim, 3) * Math.pow(reg, 2) * Math.log2(1 + medSem) * (mult >= 3 ? 1.25 : 0.75) * (1 + Math.min(0.35, Math.log2(consensus) * 0.08));
      if (!best || score > best.score) best = { score, type: cand.type, ivs, modal };
    }
  }

  if (!best || best.ivs.length < 2) {
    return { uploadBytes: rawBytes, trimmed: false, cycles: [], totalEvents: events.length };
  }

  const M = best.ivs.length;
  const modalSem = medianNum(best.ivs.slice(0, Math.max(1, M - 1)).map(x => x.count));
  const postSpans = best.ivs.filter((x, idx) => (M <= 2 || idx > 0) && x.count >= modalSem * 0.85).map(x => Number(x.end - x.start));
  const refSpan = medianNum(postSpans.length ? postSpans : best.ivs.map(x => Number(x.end - x.start)));

  const cycles = best.ivs.map((iv, idx) => {
    const spanNs = Number(iv.end - iv.start);
    let role = "steady";
    if (idx === M - 1 && (iv.count < modalSem * 0.85 || cosineSim(iv.hist, best.modal) < 0.88 || spanNs < refSpan * 0.55)) role = "tail";
    else if (spanNs > refSpan * 1.8 || (idx === 0 && M >= 3 && spanNs > refSpan * 1.22)) role = "warmup";
    return { ordinal: idx, startNs: String(iv.start), endNs: String(iv.end), spanUs: Number((spanNs / 1000).toFixed(1)), eventCount: iv.count, role };
  });

  let selectedIdx = 0;
  if (preferredOrdinal !== undefined && preferredOrdinal >= 0 && preferredOrdinal < M) {
    selectedIdx = preferredOrdinal;
  } else {
    let pool = cycles.filter(c => c.role === "steady");
    if (phase === "P" && pool.length >= 2 && pool[0].ordinal === 0) pool = pool.slice(1);
    if (!pool.length) pool = cycles.filter(c => c.role !== "tail");
    if (!pool.length) pool = cycles;
    const medUs = medianNum(pool.map(c => c.spanUs));
    selectedIdx = pool.reduce((b, c) => (Math.abs(c.spanUs - medUs) < Math.abs(b.spanUs - medUs) ? c : b)).ordinal;
  }

  const needTrim = forceTrim || rawBytes.byteLength > trimThresholdBytes;
  if (!needTrim) {
    return { uploadBytes: rawBytes, trimmed: false, cycles, selectedCycle: selectedIdx, totalEvents: events.length };
  }

  // Slice exact raw CSV lines overlapping the chosen steady cycle [lo, hi) so >200MB CSVs upload in seconds!
  const chosen = cycles[selectedIdx];
  const chosenLo = BigInt(chosen.startNs), chosenHi = BigInt(chosen.endNs);
  const outLines = [headerSlice];
  let p = firstRow.nextPos;
  while (p < csv.length) {
    const row = parseCsvRow(csv, p);
    const lineRaw = csv.slice(p, row.nextPos).replace(/[\r\n]+$/, "");
    p = row.nextPos;
    const st = parseNs(row.cells[startCol], startUnit);
    const du = parseNs(row.cells[durCol], durUnit);
    if (st !== null && du !== null && st < chosenHi && st + du > chosenLo) {
      outLines.push(lineRaw);
    }
  }
  const uploadBytes = Buffer.from(outLines.join("\n") + "\n", "utf8");
  return { uploadBytes, trimmed: true, cycles, selectedCycle: selectedIdx, totalEvents: events.length };
}

// Discover local rank captures & parallel topology on client machine / remote NPU server
export async function discoverClientCaptures(targetDir, maxDepth = 4) {
  const found = [];
  async function walk(cur, depth) {
    if (depth > maxDepth) return;
    const entries = await readdir(cur, { withFileTypes: true }).catch(() => []);
    const outEntry = entries.find(e => e.isDirectory() && !e.isSymbolicLink() && e.name === "ASCEND_PROFILER_OUTPUT");
    if (outEntry) {
      const outDir = join(cur, "ASCEND_PROFILER_OUTPUT");
      const files = await readdir(outDir).catch(() => []);
      const csv = files.find(f => /^kernel_details\.csv$/i.test(f)) ?? files.find(f => /^kernel[_ ]details.*\.csv$/i.test(f));
      if (csv) found.push(await inspectLocalRank(cur, join(outDir, csv)));
      return;
    }
    for (const e of entries) {
      if (e.isFile() && /^kernel[_ ]details.*\.csv$/i.test(e.name)) {
        found.push(await inspectLocalRank(cur, join(cur, e.name)));
      } else if (e.isDirectory() && !e.isSymbolicLink() && !["FRAMEWORK", "logs"].includes(e.name) && !e.name.startsWith("PROF_")) {
        await walk(join(cur, e.name), depth + 1);
      }
    }
  }
  await walk(targetDir, 0);
  if (!found.length) return { candidates: [], suggestedPhase: "P", suggestedHardware: "", inferredParallel: {} };

  const activeDims = PARALLEL_KEYS.filter(dim => {
    const ranks = new Set();
    let maxSize = 1;
    for (const it of found) {
      const entry = it.topology[dim];
      if (!entry) continue;
      if (Number.isInteger(entry.rank)) ranks.add(entry.rank);
      if (Number.isInteger(entry.size) && entry.size > maxSize) maxSize = entry.size;
    }
    return ranks.size > 1 || maxSize > 1;
  });
  const inferredParallel = {};
  for (const dim of activeDims) {
    let maxSize = 0;
    const distinct = new Set();
    for (const it of found) {
      const entry = it.topology[dim];
      if (!entry) continue;
      distinct.add(entry.rank);
      if (entry.size && entry.size > maxSize) maxSize = entry.size;
    }
    inferredParallel[dim] = Math.max(maxSize, distinct.size);
  }

  const sortOrder = ["pp", "dp", "pcp", "dcp", "cp", "tp", "ep"];
  found.sort((a, b) => {
    for (const dim of sortOrder) {
      const ra = a.topology[dim]?.rank, rb = b.topology[dim]?.rank;
      if (ra !== undefined && rb !== undefined && ra !== rb) return ra - rb;
    }
    if (a.globalRank !== null && b.globalRank !== null && a.globalRank !== b.globalRank) return a.globalRank - b.globalRank;
    return a.folderName.localeCompare(b.folderName);
  });

  const labelDims = ["pp", "dp", "pcp", "dcp", "cp", "tp"].filter(d => activeDims.includes(d) && (d === "pp" || d === "tp" || inferredParallel[d] > 1));
  const candidates = found.map((it, idx) => {
    let rankLabel = "";
    if (labelDims.length > 0 && labelDims.some(d => it.topology[d] !== undefined)) {
      rankLabel = labelDims.filter(d => it.topology[d] !== undefined).map(d => `${d.toUpperCase()}${it.topology[d].rank}`).join("/");
    } else if (it.globalRank !== null) {
      rankLabel = `rank ${it.globalRank}`;
    } else {
      rankLabel = found.length > 1 ? `rank ${idx}` : "rank 0";
    }
    return { ...it, rankLabel };
  });

  const hint = basename(targetDir);
  const suggestedPhase = /纯P|prefill|(?:^|[_\-\s])P(?:$|[_\-\s])/i.test(hint) || (inferredParallel.pcp ?? 0) > 1 ? "P" : "D";
  const detectedHw = candidates.map(c => c.detectedHardware).find(Boolean);
  const suggestedHardware =
    detectedHw ||
    (/(?:^|[_\-\s])A5(?:$|[_\-\s])/i.test(hint)
      ? "A5"
      : /(?:^|[_\-\s])A3(?:$|[_\-\s])/i.test(hint)
        ? "A3"
        : /(?:^|[_\-\s])(?:A2|910B)(?:$|[_\-\s])/i.test(hint)
          ? "A2"
          : "A3");
  return { candidates, suggestedPhase, suggestedHardware, inferredParallel };
}

async function inspectDeviceInfoFallback(rankDir) {
  try {
    const entries = await readdir(rankDir, { withFileTypes: true });
    const profDirs = entries.filter(e => e.isDirectory() && e.name.startsWith("PROF_"));
    for (const pd of profDirs) {
      const sub = await readdir(join(rankDir, pd.name), { withFileTypes: true }).catch(() => []);
      const devDir = sub.find(e => e.isDirectory() && /^device_\d+$/i.test(e.name));
      if (!devDir) continue;
      const devFiles = await readdir(join(rankDir, pd.name, devDir.name)).catch(() => []);
      // Explicitly skip empty *.done marker files
      const infoJson = devFiles.find(f => /^info\.json(?:\.\d+)?$/i.test(f) && !f.endsWith(".done"));
      if (!infoJson) continue;
      const raw = JSON.parse(await readFile(join(rankDir, pd.name, devDir.name, infoJson), "utf8"));
      const devInfo = Array.isArray(raw?.DeviceInfo) ? raw.DeviceInfo[0] : raw?.DeviceInfo;
      const soc = String(devInfo?.soc_version ?? raw?.platform_version ?? "");
      const aic = Number(devInfo?.ai_core_num ?? 0);
      const aiv = Number(devInfo?.aiv_num ?? 0);
      const freqMhz = Number(devInfo?.aic_frequency ?? 0);
      let hw = null;
      if (/910_95|Ascend950|A5/i.test(soc) || (aic === 32 && aiv === 64)) hw = "A5 PR (486T/112G/1.4T)";
      else if (/910_93|Ascend910_93|A3/i.test(soc) || (aic === 24 && aiv === 48)) hw = "A3";
      else if (/910B|A2/i.test(soc)) hw = aic > 0 && aic <= 24 ? "A2" : "A3";
      return { hw, soc: soc || (aic === 32 && aiv === 64 ? "Ascend950PR" : null), aiCoreNum: aic || null, aivNum: aiv || null, aicFreqMhz: freqMhz || null };
    }
  } catch {}
  return { hw: null, soc: null, aiCoreNum: null, aicFreqMhz: null };
}

async function inspectLocalRank(rankDir, csvPath) {
  const folderName = basename(rankDir);
  const topology = {};
  let globalRank = null;
  for (const dim of PARALLEL_KEYS) {
    const m = new RegExp(`(?:^|[_\\-\\s])${dim}(\\d+)(?:$|[_\\-\\s])`, "i").exec(folderName);
    if (m) topology[dim] = { rank: Number(m[1]), size: null };
  }
  const rkMatch = /(?:^|[_\-\s])rank[_\-]?(\d+)(?:$|[_\-\s])/i.exec(folderName);
  if (rkMatch) globalRank = Number(rkMatch[1]);
  try {
    const meta = JSON.parse(await readFile(join(rankDir, "profiler_metadata.json"), "utf8"));
    for (const info of Object.values(meta?.parallel_group_info ?? {})) {
      const gName = String(info?.group_name ?? "").toLowerCase().trim();
      if (!PARALLEL_KEYS.includes(gName)) continue;
      topology[gName] = {
        rank: Number.isInteger(info?.group_rank) ? info.group_rank : (topology[gName]?.rank ?? 0),
        size: Array.isArray(info?.global_ranks) ? info.global_ranks.length : null,
      };
    }
  } catch {}
  try {
    const entries = await readdir(rankDir);
    const infoFile = entries.find(n => /^profiler_info_\d+\.json$/i.test(n));
    if (infoFile) {
      const infoRaw = JSON.parse(await readFile(join(rankDir, infoFile), "utf8"));
      if (Number.isInteger(infoRaw?.rank_id) && globalRank === null) globalRank = infoRaw.rank_id;
    }
  } catch {}
  const devFallback = await inspectDeviceInfoFallback(rankDir);
  const st = await stat(csvPath);
  return {
    folderName,
    csvPath,
    csvName: basename(csvPath),
    sizeBytes: st.size,
    globalRank,
    topology,
    detectedHardware: devFallback.hw,
    deviceMeta: devFallback.soc ? devFallback : undefined,
  };
}
