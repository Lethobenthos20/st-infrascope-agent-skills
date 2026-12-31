#!/usr/bin/env node
import { mkdir, readFile, stat, writeFile } from "node:fs/promises";
import { existsSync } from "node:fs";
import { basename, join, resolve } from "node:path";
import { homedir, hostname, tmpdir } from "node:os";
import { createHash } from "node:crypto";
import { spawn } from "node:child_process";
import { parseArgs } from "node:util";
import { fileURLToPath } from "node:url";
import { PARALLEL_KEYS, discoverClientCaptures, scanAndMaybeTrimCsv } from "./local-analyzer.mjs";
import { checkRemoteSkillUpdate, performSelfUpdate } from "./skill-updater.mjs";

import { extractManifest, prepareSemanticCapture } from "./semantic-publish.mjs";
import {compileAndUpload} from "./report.mjs";

const [command, ...args] = process.argv.slice(2);
const strNames = [
  "url", "meta", "source", "file", "analysis", "report", "stage-map", "utilization",
  "run", "runs", "manifest", "out", "model", "annotations", "dir", "version", "phase", "hardware", "workload", "rank",
  "account", "password", "code", "ontology", "rules", "patch", "rule-delta", "min-mapped-pct",
  "diagnosis", "semantic-out", "aisbench-summary", "source-info", "executed-script", "pr", "metric-badge",
];
const { values } = parseArgs({
  args,
  options: {
    ...Object.fromEntries(strNames.map(name => [name, { type: "string" }])),
    "dedupe-pp": { type: "boolean" },
    "trim-window": { type: "boolean" },
    "no-report": { type: "boolean" },
    "auto-update": { type: "boolean" },
    "sync-checkout": { type: "boolean" },
    "strict-structure": { type: "boolean" },
    help: { type: "boolean" },
  },
});

const AUTH_DIR = join(homedir(), ".kernelscope");
const AUTH_FILE = join(AUTH_DIR, "auth.json");
const DEFAULT_ORIGIN = "http://100.105.32.131:8088/";

async function loadAuth() {
  if (!existsSync(AUTH_FILE)) return null;
  try {
    return JSON.parse(await readFile(AUTH_FILE, "utf8"));
  } catch {
    return null;
  }
}

async function saveAuth(data) {
  await mkdir(AUTH_DIR, { recursive: true });
  await writeFile(AUTH_FILE, JSON.stringify(data, null, 2), { encoding: "utf8", mode: 0o600 });
}

const cachedAuth = await loadAuth();
const rawBase = values.url ?? process.env.KERNELSCOPE_URL ?? (cachedAuth?.url ? cachedAuth.url.replace(/\/+$/, "") + "/" : DEFAULT_ORIGIN);
const base = new URL(rawBase.endsWith("/") ? rawBase : rawBase + "/");
if (!["http:", "https:"].includes(base.protocol) || base.pathname !== "/" || base.username || base.password || base.search || base.hash) {
  throw Error("--url 应为工作台 origin（如 http://100.105.32.131:8088/）");
}

const sha = bytes => createHash("sha256").update(bytes).digest("hex");
const segment = encodeURIComponent;
const jsonFile = async name => JSON.parse((await readFile(required(name), "utf8")).replace(/^\uFEFF/, ""));

function required(key) {
  if (!values[key]) throw Error("缺少 --" + key);
  return values[key];
}

function authHeaders(extra = {}) {
  const token = process.env.KERNELSCOPE_TOKEN || cachedAuth?.token;
  const linkHeaders = {};
  if (values.pr) linkHeaders["x-st-link-pr"] = String(values.pr);
  if (values["metric-badge"]) linkHeaders["x-st-metric-badge"] = String(values["metric-badge"]);
  return token ? { authorization: `Bearer ${token}`, ...linkHeaders, ...extra } : { ...linkHeaders, ...extra };
}

async function request(path, init = {}) {
  const headers = authHeaders(init.headers ?? {});
  const response = await fetch(new URL(path, base), { ...init, headers, redirect: "error", signal: AbortSignal.timeout(360000) });
  if (!response.ok) {
    const message = await response.text();
    throw Error(`${response.status} ${path} ${message.slice(0, 350)}`);
  }
  return response;
}

async function api(path, init) {
  return (await request(path, init)).json();
}
const jsonBody = body => ({ method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });

function tryOpenBrowser(url) {
  try {
    if (process.platform === "win32") spawn("cmd", ["/c", "start", "", url], { detached: true, stdio: "ignore" }).unref();
    else if (process.platform === "darwin") spawn("open", [url], { detached: true, stdio: "ignore" }).unref();
    else spawn("xdg-open", [url], { detached: true, stdio: "ignore" }).unref();
  } catch {}
}

async function loginFlow() {
  const originStr = base.href.replace(/\/+$/, "");
  if (values.code) {
    const resp = await fetch(new URL(`/api/auth/cli?code=${segment(values.code.trim())}`, base));
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok || data.status !== "approved" || !data.token) {
      throw Error(data.error || "授权口令无效、未批准或已使用，请在网页端重新点击生成");
    }
    await saveAuth({ url: originStr, token: data.token, session: data.session, updatedAt: new Date().toISOString() });
    console.log(JSON.stringify({ ok: true, url: originStr, account: data.session.account, role: data.session.role, authFile: AUTH_FILE }, null, 2));
    return;
  }
  if (values.account && values.password) {
    const res = await api("/api/auth/cli", jsonBody({ action: "login", account: values.account, password: values.password }));
    await saveAuth({ url: originStr, token: res.token, session: res.session, updatedAt: new Date().toISOString() });
    console.log(JSON.stringify({ ok: true, url: originStr, account: res.session.account, role: res.session.role, authFile: AUTH_FILE }, null, 2));
    return;
  }
  const started = await api("/api/auth/cli", jsonBody({ action: "start", deviceName: hostname() }));
  const authUrl = `${originStr}${started.authUrlPath}`;
  console.error(`请在浏览器打开以下链接完成一次授权：\n  ${authUrl}`);
  tryOpenBrowser(authUrl);
  const deadline = Date.now() + 10 * 60 * 1000;
  while (Date.now() < deadline) {
    await new Promise(r => setTimeout(r, 1500));
    const resp = await fetch(new URL(`/api/auth/cli?code=${segment(started.code)}`, base));
    const data = await resp.json().catch(() => ({}));
    if (resp.ok && data.status === "approved") {
      await saveAuth({ url: originStr, token: data.token, session: data.session, updatedAt: new Date().toISOString() });
      console.log(JSON.stringify({ ok: true, url: originStr, account: data.session.account, role: data.session.role, authFile: AUTH_FILE }, null, 2));
      return;
    }
    if (resp.status >= 400 && data.status !== "pending") throw Error(data.error || "授权失败或已过期");
  }
  throw Error("等待浏览器授权超时");
}

async function resolveModel(label, create = false) {
  const { models } = await api("/api/models");
  const matches = models.filter(model => model.id === label || model.name === label);
  if (matches.length === 1) return matches[0];
  if (matches.length > 1) throw Error("模型名称有歧义，请指定模型 ID");
  if (!create) throw Error("模型未登记，请先发布模型架构或指定已有模型（auto-publish 支持自动新建模型）");
  try {
    return (await api("/api/models", jsonBody({ name: label }))).model;
  } catch (error) {
    if (!error.message.startsWith("409 ")) throw error;
    return resolveModel(label);
  }
}

export function workloadSummary(meta) {
  if (!["P", "D"].includes(meta.phase) || !["model", "version", "hardware", "rank"].every(k => typeof meta[k] === "string" && meta[k].trim())) {
    throw Error("负载 JSON 需含 model、version、hardware、phase、rank，phase 为 P 或 D");
  }
  if (meta.version.length > 120) throw Error("version 最多 120 字");
  const count = (key, value, percentage = false) => {
    if (value === null || value === undefined) return "?";
    if (Number.isInteger(value) && value >= 0 && (!percentage || value <= 100)) return String(value) + (percentage ? "%" : "");
    if (typeof value === "string" && (percentage ? /^\d+(?:\.\d+)?%$/.test(value) && parseFloat(value) <= 100 : /^(?:~\d+|\d+-\d+)$/.test(value))) return value;
    if (percentage && typeof value === "number" && Number.isFinite(value) && value >= 0 && value <= 100) return value + "%";
    throw Error(key + " 需为数字、约数、范围或 null");
  };
  const pc = meta.prefixCache ?? "?";
  if (!["on", "off", "?"].includes(pc)) throw Error("prefixCache 需为 on、off 或 null");
  const precision = meta.precision ?? "?";
  if (typeof precision !== "string" || !/^[A-Za-z0-9+_.?/-]{1,24}$/.test(precision)) throw Error("precision 格式无效");

  const par = meta.parallel && typeof meta.parallel === "object" ? meta.parallel : {};
  const extraKeys = Object.keys(par).filter(k => !PARALLEL_KEYS.includes(k));
  const activeParallel = [...PARALLEL_KEYS, ...extraKeys].filter(k => {
    const v = par[k];
    if (v === undefined || v === null) return ["dp", "tp", "pp"].includes(k) && Object.keys(par).length === 0;
    if (typeof v === "number") return v > 1 || ["dp", "tp", "pp"].includes(k);
    return true;
  });
  const parallelText = (activeParallel.length ? activeParallel : ["dp", "tp", "pp"])
    .map(k => k.toUpperCase() + count(k, par[k]))
    .join("/");

  const tail = meta.mtp !== null && meta.mtp !== undefined && meta.mtp !== 0
    ? `${precision}/MTP ${count("mtp", meta.mtp)}`
    : precision;

  const workload = [
    "入 " + count("inputTokens", meta.inputTokens) + "/出 " + count("outputTokens", meta.outputTokens),
    "并发 " + count("concurrency", meta.concurrency) + "/活跃 " + count("runningRequests", meta.runningRequests),
    "PC " + pc + "/命中 " + count("prefixHitPct", meta.prefixHitPct, true),
    parallelText,
    tail,
  ].join("｜");
  if (workload.length > 150) throw Error("负载摘要超长，请使用精简字段");
  return workload;
}

async function appendFile(form, key, path, bytes) {
  form.set(key, new Blob([bytes ?? await readFile(path)]), basename(path));
}

async function attach(runId) {
  return compileAndUpload(runId,request,{report:values.report,manifest:values.manifest,out:values.out});
}

async function applyAnnotations(runId) {
  if (!values.annotations) return;
  const path = "/api/runs/" + segment(runId);
  const { data, annotations, groups } = await api(path);
  const plans = await jsonFile("annotations");
  const ids = new Set(data.rows.map(row => row.id));
  const linked = new Set(groups.flatMap(group => group.rowIds));
  const candidates = Object.entries(plans).filter(([id]) => !Object.hasOwn(annotations, id) && !linked.has(id));
  for (const [id, plan] of candidates) {
    if (
      !ids.has(id) || !plan || !["未标记", "可消除", "可融合", "可优化", "可多流优化"].includes(plan.action ?? "未标记") ||
      (plan.savingPct !== undefined && (!Number.isFinite(plan.savingPct) || plan.savingPct < 0 || plan.savingPct > 100)) ||
      (plan.savingUs != null && (!Number.isFinite(plan.savingUs) || plan.savingUs < 0))
    ) {
      throw Error("无效的标注方案 " + id);
    }
  }
  for (const [rowId, annotation] of candidates) {
    await api(path, { ...jsonBody({ rowId, annotation }), method: "PATCH" });
  }
}

function runLink(runId, phase, report, modelId) {
  const url = new URL(base);
  if (modelId) url.searchParams.set("model", modelId);
  url.searchParams.set("run", runId);
  url.searchParams.set("phase", phase);
  if (report) url.searchParams.set("view", "report");
  return url.href;
}

async function syncRemoteEffectiveRules(modelLabel, hardware) {
  if (values["rule-delta"]) {
    const ruleDelta = await jsonFile("rule-delta");
    const patched = await api("/api/registry", jsonBody({ modelId: modelLabel, hardware, ruleDelta }));
    console.error(`已同步增量规则 -> ${patched.modelId}/${patched.dialect} (${patched.rulePackVersion}, +${patched.addedRules} rules, +${patched.addedResiduals} residuals)`);
  }
  if (values.rules || !hardware) return values;
  try {
    const res = await request(`/api/registry?effective=1&modelId=${segment(modelLabel)}&dialect=${segment(hardware)}`);
    const raw = await res.text();
    const parsed = JSON.parse(raw);
    if (parsed?.schemaVersion === "ks-rulepack/1") {
      const dir = join(tmpdir(), "ks-remote-rules");
      await mkdir(dir, { recursive: true });
      const file = join(dir, `${parsed.modelId}.${parsed.dialect}.${sha(Buffer.from(raw)).slice(0, 12)}.rules.json`);
      await writeFile(file, raw, "utf8");
      return { ...values, rules: file };
    }
  } catch {}
  return values;
}

// One-command end-to-end local/remote analysis + HTML report generation + parallel upload + multi-rank grouping
async function autoPublishFlow(skillUpdate) {
  const modelLabel = required("model");

  let items = [];
  let suggestedPhase = "P";
  let suggestedHardware = "A3";
  let inferredParallel = {};

  if (values.file || values.source) {
    const filePath = values.file ?? values.source;
    const st = await stat(filePath);
    if (!st.isFile()) throw Error("文件不存在: " + filePath);
    items = [{
      folderName: basename(resolve(filePath, "..")),
      csvPath: filePath,
      csvName: basename(filePath),
      sizeBytes: st.size,
      rankLabel: values.rank ?? "rank 0",
      topology: {},
    }];
  } else if (values.dir) {
    const disc = await discoverClientCaptures(values.dir);
    if (!disc.candidates.length) throw Error("所选目录中未发现 kernel_details CSV: " + values.dir);
    suggestedPhase = disc.suggestedPhase;
    suggestedHardware = disc.suggestedHardware;
    inferredParallel = disc.inferredParallel;
    items = disc.candidates;
    if (values["dedupe-pp"] && items.some(c => c.topology?.pp !== undefined)) {
      const seen = new Set();
      items = items.filter(c => {
        const pp = c.topology?.pp?.rank;
        if (pp === undefined) return true;
        if (seen.has(pp)) return false;
        seen.add(pp);
        return true;
      });
    }
  } else {
    throw Error("请指定 --dir <本地采集目录> 或 --file <kernel_details.csv>");
  }

  const phase = values.phase ?? suggestedPhase;
  if (!["P", "D"].includes(phase)) throw Error("--phase 必须为 P 或 D");
  const version = values.version ?? (values.dir ? basename(resolve(values.dir)) : basename(items[0].csvPath, ".csv"));
  const hardware = values.hardware ?? suggestedHardware;
  const topoSummary = PARALLEL_KEYS.filter(k => (inferredParallel[k] ?? 0) > 1).map(k => `${k.toUpperCase()}${inferredParallel[k]}`).join("/");
  const workload = values.workload ?? topoSummary;

  // Step 1: Local fast cycle scan across all ranks + cross-rank steady cycle alignment + large-CSV window auto-trimming
  const rawBuffers = await Promise.all(items.map(it => readFile(it.csvPath)));
  const scan = (bytes, index, options) => /\.csv$/i.test(items[index].csvPath)
    ? scanAndMaybeTrimCsv(bytes, phase, options)
    : {cycles:[],trimmed:false,uploadBytes:bytes};
  const initialScans = rawBuffers.map((buf,i) => scan(buf,i,{ forceTrim: false, trimThresholdBytes: Infinity }));
  let alignedOrdinal;
  const firstLen = initialScans[0]?.cycles?.length ?? 0;
  if (items.length >= 2 && firstLen >= 2 && initialScans.every(s => s.cycles?.length === firstLen)) {
    const commonSteady = initialScans[0].cycles
      .filter((_, idx) => (phase === "P" && firstLen > 2 ? idx > 0 : true) && initialScans.every(s => s.cycles[idx]?.role === "steady"))
      .map(c => c.ordinal);
    if (commonSteady.length > 0) alignedOrdinal = commonSteady[Math.floor(commonSteady.length / 2)];
  }

  const prepared = rawBuffers.map((buf, idx) =>
    scan(buf, idx, {
      forceTrim: Boolean(values["trim-window"]),
      trimThresholdBytes: 200 * 1024 * 1024,
      preferredOrdinal: alignedOrdinal,
    })
  );



  const compileOptions = await syncRemoteEffectiveRules(modelLabel, hardware);
  const semantic = [];
  for (const [i, item] of items.entries()) {
    semantic.push(await prepareSemanticCapture({model:modelLabel, hardware, version, phase, rank:item.rankLabel,workload,parallel:inferredParallel},
      item.csvPath, prepared[i].uploadBytes, {...compileOptions,trimmed:prepared[i].trimmed}));
  }
  const model = await resolveModel(modelLabel, true);

  // Step 2: 4-way parallel upload + server-verified HTML report generation & attachment
  const results = new Array(items.length);
  let cursor = 0;
  const workers = Array.from({ length: Math.min(4, items.length) }, async () => {
    while (cursor < items.length) {
      const i = cursor++;
      const it = items[i];
      const prep = prepared[i];
      const form = new FormData();
      form.set("modelId", model.id);
      form.set("version", version);
      form.set("title", items.length > 1 ? `${version} · ${phase} · ${it.rankLabel}` : version);
      form.set("phase", phase);
      form.set("hardware", hardware);
      form.set("workload", workload);
      form.set("rank", it.rankLabel);
      form.set("file", new Blob([prep.uploadBytes]), it.csvName);
      if(values.analysis)await appendFile(form,"analysis",values.analysis);

      const { run } = await api("/api/captures", { method: "POST", body: form });

      const { structurePreflight, ...exitCasePayload } = semantic[i];
      await api("/api/exit-cases", jsonBody({...exitCasePayload, runId:run.id}));
      let attachedReport = false;
      if (!values["no-report"]) {
        await attach(run.id);
        attachedReport = true;
      }

      results[i] = {
        runId: run.id,
        rank: it.rankLabel,
        rowCount: run.rowCount,
        trimmed: prep.trimmed,
        attachedReport,
        structure: structurePreflight,
        evaluateUrl: runLink(run.id, phase, false, model.id),
        reportUrl: runLink(run.id, phase, true, model.id),
      };
      console.error(`  [${i + 1}/${items.length}] 已发布 ${it.rankLabel} -> ${run.id}${prep.trimmed ? " (大文件已提取稳态窗口)" : ""}`);
    }
  });
  await Promise.all(workers);

  // Step 3: Auto-bind multi-rank group
  let group = null;
  if (results.length >= 2) {
    const res = await api("/api/full-report-groups", jsonBody({
      ranks: results.map(r => ({ id: r.runId, rank: r.rank })),
    }));
    group = res.group;
  }

  console.log(JSON.stringify({
    ok: true,
    model,
    version,
    phase,
    hardware,
    workload,
    alignedSteadyCycle: alignedOrdinal !== undefined ? alignedOrdinal : (prepared[0]?.selectedCycle ?? null),
    runs: results,
    group,
    primaryEvaluateUrl: results[0]?.evaluateUrl,
    primaryReportUrl: results[0]?.reportUrl,
    skillUpdate,
  }, null, 2));
}

async function main() {
  if (values.help || !command || command === "--help" || command === "help") {
    console.log(`KernelScope 本地 Agent 一键分析与上传客户端 (默认平台: ${DEFAULT_ORIGIN})

认证与版本自更新命令:
  login [--code <网页端免密绑定口令>] [--account <工号> --password <密码>] [--url <origin>]
  whoami [--url <origin>]
  check-update [--url <origin>]
  self-update [--url <origin>]
  models [--url <origin>]

一键全自动分析生成报告并上传 (适用于任意模型单卡/多卡目录/超大CSV，可选 --auto-update):
  auto-publish --dir <本地采集目录> --model <模型ID或新名称> [--version <版本名>] [--phase P|D] [--hardware A3] [--workload ...] [--dedupe-pp] [--trim-window]
  auto-publish --file <kernel_details.csv> --model <模型ID或新名称> --version <版本名> [--phase P|D] [--hardware A3] [--rank 0]

深度定制报告与架构发布:
  publish-architecture --model <id或名称> --report <architecture.html>
  map-capture --meta <workload.json> --source <csv> [--patch <rule-patch.json>]
  publish-timing --meta <workload.json> --run <measurement-id> --aisbench-summary <summary.json>
  publish-capture --meta <workload.json> --source <csv> [--analysis <normalized.json>] [--report <report.html> --manifest <capture.json>] [--annotations <json>]
  attach-report --run <id> --meta <workload.json> --source <csv> [--report <report.html> --manifest <capture.json>]
  group-runs --runs <id1:rank1,id2:rank2,...>

服务器本机归档快捷导入:
  scan-dir --dir <服务器归档子路径>
  ingest-dir --dir <服务器归档子路径> --model <id或名称> --version <版本名> [--phase P|D] [--dedupe-pp]`);
    return;
  }

  if (command === "check-update") {
    console.log(JSON.stringify(await checkRemoteSkillUpdate(base, import.meta.url), null, 2));
    return;
  }
  if (command === "self-update") {
    console.log(JSON.stringify(await performSelfUpdate(base, import.meta.url, { syncCheckout: Boolean(values["sync-checkout"]) }), null, 2));
    return;
  }

  if (command === "publish-timing") {
    const meta = await jsonFile("meta");
    const evidence = await extractManifest(meta, required("meta"), values);
    const res = await api("/api/exit-cases",jsonBody({...evidence, role:"timing_only",
      runId:required("run"), versionLabel:meta.version}));
    console.log(JSON.stringify(res,null,2));
    return;
  }
  if (command === "map-capture") {
    const meta=await jsonFile("meta");
    const source=required("source");
    const {semanticIr,structurePreflight}=await prepareSemanticCapture(meta,source,await readFile(source),values);
    console.log(JSON.stringify({mappedTimePct:semanticIr.coverage.mappedTimePct,conservation:semanticIr.conservation,structure:structurePreflight}));
    return;
  }

  // Automatic non-blocking remote skill version & hash check on every CLI invocation
  let skillUpdate = await checkRemoteSkillUpdate(base, import.meta.url);
  if (skillUpdate.outdated) {
    if (values["auto-update"] || process.env.KERNELSCOPE_AUTO_UPDATE === "1") {
      const upd = await performSelfUpdate(base, import.meta.url, { syncCheckout: Boolean(values["sync-checkout"]) });
      console.error(`[KernelScope 技能自更新] 已自动升级技能包 v${upd.previousVersion} -> v${upd.version} (${upd.bundleHash})`);
      skillUpdate = { ...skillUpdate, outdated: false, incompatible: false, autoUpdatedTo: upd.version, autoUpdatedHash: upd.bundleHash };
    } else if (skillUpdate.incompatible) {
      throw Error(
        `本地技能包版本 (v${skillUpdate.localVersion}) 低于平台最低兼容版本 (v${skillUpdate.minCompatibleVersion})，请先执行一键升级:\n  ${skillUpdate.updateCommand}`
      );
    } else if (skillUpdate.sourceCheckout) {
      // Source checkout is not rewritten by self-update: tell the user to pull the matching checkout instead.
      console.error(
        `[KernelScope] 当前从源码检出运行 v${skillUpdate.localVersion}，平台为 v${skillUpdate.latestVersion}；` +
        `源码检出不会自动改写，请 git pull 或在对应站点的检出下运行。`
      );
    } else {
      console.error(
        `[KernelScope 技能更新提示] 检测到平台技能包新版本 v${skillUpdate.latestVersion} (${skillUpdate.latestHash})，当前本地为 v${skillUpdate.localVersion}${skillUpdate.localHash ? ` (${skillUpdate.localHash})` : ""}。\n` +
        `  更新说明: ${skillUpdate.changelog}\n` +
        `  一键升级: ${skillUpdate.updateCommand}`
      );
    }
  }

  if (command === "login") { await loginFlow(); return; }
  if (command === "whoami") {
    const sess = await api("/api/auth/session");
    console.log(JSON.stringify({ ...sess, skillUpdate }, null, 2));
    return;
  }
  if (command === "models") {
    const mods = await api("/api/models");
    console.log(JSON.stringify({ ...mods, skillUpdate }, null, 2));
    return;
  }
  if (command === "patch-rules") {
    const res = await api("/api/registry", jsonBody({
      modelId: required("model"),
      hardware: required("hardware"),
      ruleDelta: await jsonFile("rule-delta"),
    }));
    console.log(JSON.stringify({ ...res, skillUpdate }, null, 2));
    return;
  }
  if (command === "auto-publish" || command === "publish-dir") { await autoPublishFlow(skillUpdate); return; }
  if (command === "scan-dir") {
    console.log(JSON.stringify(await api("/api/captures/local-batch?dir=" + segment(values.dir ?? "")), null, 2));
    return;
  }
  if (command === "ingest-dir") {
    const dir = required("dir");
    const model = await resolveModel(required("model"), true);
    const scanned = await api("/api/captures/local-batch?dir=" + segment(dir));
    const phase = values.phase ?? scanned.suggestedPhase ?? "P";
    const version = values.version ?? scanned.suggestedVersion;
    if (!version) throw Error("请通过 --version 指定版本名称");
    const res = await api("/api/captures/local-batch", jsonBody({
      modelId: model.id,
      version,
      phase,
      hardware: values.hardware ?? scanned.suggestedHardware ?? "",
      workload: values.workload ?? scanned.suggestedWorkload ?? "",
      directory: scanned.currentDir || dir,
      dedupePp: Boolean(values["dedupe-pp"]),
      alignCycles: true,
      autoGroup: true,
    }));
    for(const run of res.runs??[])await attach(run.id);
    console.log(JSON.stringify({ ...res, workbenchUrl: res.runs?.[0] ? runLink(res.runs[0].id, phase, false, model.id) : base.href }, null, 2));
    return;
  }
  if (command === "group-runs") {
    const ranks = required("runs").split(",").map(item => {
      const sepIdx = item.indexOf(":");
      if (sepIdx <= 0) throw Error("--runs 格式应为 id1:rank1,id2:rank2");
      return { id: item.slice(0, sepIdx).trim(), rank: item.slice(sepIdx + 1).trim() };
    });
    console.log(JSON.stringify(await api("/api/full-report-groups", jsonBody({ ranks })), null, 2));
    return;
  }
  if (command === "publish-architecture") {
    const file = required("report");
    if (!/\.html?$/i.test(file)) throw Error("架构报告需为 HTML");
    const form = new FormData();
    await appendFile(form, "file", file);
    const model = await resolveModel(required("model"), true);
    const path = "/api/models/" + segment(model.id) + "/architecture";
    const { version } = await api(path, { method: "POST", body: form });
    const report = new URL(path + "?view=report&version=" + segment(version.id), base);
    const published = await request(report.href);
    await published.body?.cancel();
    console.log(JSON.stringify({ model, version, report: report.href }, null, 2));
    return;
  }

  if (command !== "publish-capture" && command !== "attach-report") throw Error("未知命令 " + command);
  const meta = await jsonFile("meta");
  const workload = workloadSummary(meta);

  const raw = required("source");

  const rawBytes = await readFile(raw);
  const prep = !/\.csv$/i.test(raw)?{uploadBytes:rawBytes,trimmed:false}:scanAndMaybeTrimCsv(rawBytes, meta.phase, { forceTrim: Boolean(values["trim-window"]), trimThresholdBytes: 200 * 1024 * 1024 });
  const source = prep.uploadBytes;
  const compileOptions = await syncRemoteEffectiveRules(meta.semanticModelId || meta.model, meta.hardware);
  const semantic=await prepareSemanticCapture(meta, raw, source, {...compileOptions,trimmed:prep.trimmed});
  const model=await resolveModel(meta.model, true);
  if(values["stage-map"]||values.utilization)throw Error("Supply approved stage/utilization evidence on the capture before compiling the trusted input");
  let runId = values.run;
  if (command === "attach-report") required("run");
  else {
    const { runs } = await api("/api/runs");
    const found = runs.filter(r => r.modelId === model.id && r.version === meta.version && r.rank === meta.rank && r.phases.join(",") === meta.phase);
    if (found.length > 1) throw Error("存在多条同标识记录，请指定 --run 并用 attach-report");
    runId = found[0]?.id;
    if (!runId) {
      const form = new FormData();
      for (const [key, value] of Object.entries({ modelId: model.id, version: meta.version, hardware: meta.hardware, rank: meta.rank, phase: meta.phase, workload })) {
        form.set(key, value);
      }
      await appendFile(form, "file", raw, source);
      if (values.analysis) await appendFile(form, "analysis", values.analysis);
      runId = (await api("/api/captures", { method: "POST", body: form })).run.id;
      console.error("已登记 run " + runId);
    }
  }
  const path = "/api/runs/" + segment(runId);
  const { run } = await api(path);
  if (run.modelId !== model.id || run.phases.join(",") !== meta.phase || (run.rank && run.rank !== meta.rank)) {
    throw Error("模型、阶段或 rank 与既有记录不符");
  }
  try {
    const uploaded = Buffer.from(await (await request(path + "/file")).arrayBuffer());
    if (sha(uploaded) !== sha(source)) throw Error("已有记录的 CSV 不同，请使用新版本");
    const { structurePreflight, ...exitCasePayload } = semantic;
    await api("/api/exit-cases", jsonBody({...exitCasePayload, runId}));
    await applyAnnotations(runId);
    if(values.diagnosis)await api(path+"/report?view=diagnosis",{method:"PUT",headers:{"content-type":"application/json"},body:JSON.stringify(await jsonFile("diagnosis"))});
    const status = await attach(runId);
    const report = await request("/skill-reports/" + segment(runId) + "/report.html?embedded=1", { method: "HEAD" });
    await report.body?.cancel();
    console.log(JSON.stringify({
      runId,
      workload,
      structure: structurePreflight,
      report: runLink(runId, meta.phase, true, model.id),
      evaluate: runLink(runId, meta.phase, false, model.id),
      reusedReport: Boolean(status.existing),
    }, null, 2));
  } catch (error) {
    error.message="run "+runId+" 已登记，可用 attach-report 继续。 "+error.message;throw error;
  }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().catch(error => {
    console.error(error.message);
    process.exitCode = error.code === "NEED_RULE_PATCH" ? 42 : 1;
  });
}
