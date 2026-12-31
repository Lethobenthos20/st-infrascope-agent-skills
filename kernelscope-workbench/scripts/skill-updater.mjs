import { chmod, cp, mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { existsSync } from "node:fs";
import { randomUUID } from "node:crypto";
import { homedir } from "node:os";
import { dirname, isAbsolute, join, normalize, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { inflateRawSync } from "node:zlib";

const SKILL_NAMES = [
  "st-infrascope-agent",
  "ascend-precision-guard",
  "vllm-ascend-code-hygiene",
  "ascend-operator-tuning",
  "triton-ascend-optimize",
  "rsi-evolution",
  "team-pitfall-guard",
  "vllm-ascend-main-install",
  "discover-vllm-ascend-runtime",
  "ascend-operator-efficiency-analysis",
  "ascend-operator-analysis",
  "model-architecture-analysis",
  "kernelscope-workbench",
  "kernelscope-publish",
];

// Standard IEEE 802.3 CRC-32 table for verifying downloaded bundle.zip integrity
const crcTable = new Uint32Array(256);
for (let i = 0; i < 256; i++) {
  let c = i;
  for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
  crcTable[i] = c >>> 0;
}

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c = crcTable[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

export function compareSemver(a, b) {
  const pa = String(a || "0.0.0").replace(/^v/i, "").split(".").map(n => parseInt(n, 10) || 0);
  const pb = String(b || "0.0.0").replace(/^v/i, "").split(".").map(n => parseInt(n, 10) || 0);
  for (let i = 0; i < 3; i++) {
    const da = pa[i] ?? 0, db = pb[i] ?? 0;
    if (da !== db) return da < db ? -1 : 1;
  }
  return 0;
}

export async function readLocalManifest(scriptMetaUrl) {
  const scriptDir = dirname(fileURLToPath(scriptMetaUrl));
  const skillDir = resolve(scriptDir, "..");
  const installedManifest = join(skillDir, ".skill-bundle-manifest.json");
  if (existsSync(installedManifest)) {
    try {
      const parsed = JSON.parse(await readFile(installedManifest, "utf8"));
      return {
        version: String(parsed.version || "0.0.1"),
        bundleHash: parsed.bundleHash ? String(parsed.bundleHash) : null,
        releasedAt: parsed.releasedAt || null,
        sourceCheckout: false,
      };
    } catch {}
  }
  const repoMeta = resolve(skillDir, "..", "skill-bundle.json");
  if (existsSync(repoMeta)) {
    try {
      const parsed = JSON.parse(await readFile(repoMeta, "utf8"));
      return {
        version: String(parsed.version || "0.0.1"),
        bundleHash: null,
        releasedAt: parsed.releasedAt || null,
        sourceCheckout: true,
      };
    } catch {}
  }
  return { version: "0.0.1", bundleHash: null, releasedAt: null, sourceCheckout: false };
}

export async function checkRemoteSkillUpdate(baseUrl, scriptMetaUrl) {
  const scriptPath = fileURLToPath(scriptMetaUrl);
  const local = await readLocalManifest(scriptMetaUrl);
  try {
    const resp = await fetch(new URL("/api/skills/manifest.json", baseUrl), {
      headers: { "cache-control": "no-cache" },
      signal: AbortSignal.timeout(2500),
    });
    if (!resp.ok) {
      return { checked: false, outdated: false, incompatible: false, localVersion: local.version, localHash: local.bundleHash };
    }
    const remote = await resp.json();
    const incompatible = compareSemver(local.version, remote.minCompatibleVersion || "0.0.1") < 0;
    const cmp = compareSemver(local.version, remote.version);
    // Source checkouts are advanced by git/release, not by self-update: only flag when BEHIND the platform.
    // Installed copies compare both semver and content hash.
    const outdated =
      incompatible ||
      (local.sourceCheckout ? cmp < 0 : cmp !== 0) ||
      (local.bundleHash !== null && Boolean(remote.bundleHash) && local.bundleHash !== remote.bundleHash);

    return {
      checked: true,
      outdated,
      incompatible,
      sourceCheckout: local.sourceCheckout,
      checkoutBehind: local.sourceCheckout && cmp < 0,
      checkoutAhead: local.sourceCheckout && cmp > 0,
      localVersion: local.version,
      localHash: local.bundleHash,
      latestVersion: String(remote.version || "0.0.1"),
      latestHash: remote.bundleHash || null,
      minCompatibleVersion: String(remote.minCompatibleVersion || "0.0.1"),
      releasedAt: remote.releasedAt || null,
      changelog: String(remote.changelog || ""),
      updateCommand: `node "${scriptPath}" self-update`,
    };
  } catch {
    return { checked: false, outdated: false, incompatible: false, localVersion: local.version, localHash: local.bundleHash };
  }
}

// Pure Node.js PKZIP extractor with CRC-32 integrity check and path-traversal protection
export function parseZipEntries(zipBuf) {
  // Locate End of Central Directory (0x06054b50) scanning backwards from end
  let eocdOffset = -1;
  const minPos = Math.max(0, zipBuf.length - 65558);
  for (let i = zipBuf.length - 22; i >= minPos; i--) {
    if (zipBuf.readUInt32LE(i) === 0x06054b50) {
      eocdOffset = i;
      break;
    }
  }
  if (eocdOffset < 0) throw new Error("无效的技能包 ZIP 格式（未找到 EOCD）");

  const entryCount = zipBuf.readUInt16LE(eocdOffset + 10);
  const cdSize = zipBuf.readUInt32LE(eocdOffset + 12);
  const cdOffset = zipBuf.readUInt32LE(eocdOffset + 16);
  if (cdOffset + cdSize > zipBuf.length) throw new Error("技能包 ZIP 中央目录越界");

  const files = [];
  let ptr = cdOffset;
  for (let i = 0; i < entryCount; i++) {
    if (zipBuf.readUInt32LE(ptr) !== 0x02014b50) throw new Error("技能包 ZIP 中央目录头损坏");
    const method = zipBuf.readUInt16LE(ptr + 10);
    const expectedCrc = zipBuf.readUInt32LE(ptr + 16);
    const compSize = zipBuf.readUInt32LE(ptr + 20);
    const uncompSize = zipBuf.readUInt32LE(ptr + 24);
    const nameLen = zipBuf.readUInt16LE(ptr + 28);
    const extraLen = zipBuf.readUInt16LE(ptr + 30);
    const commentLen = zipBuf.readUInt16LE(ptr + 32);
    const localHeaderOffset = zipBuf.readUInt32LE(ptr + 42);
    const rawName = zipBuf.subarray(ptr + 46, ptr + 46 + nameLen).toString("utf8");
    ptr += 46 + nameLen + extraLen + commentLen;

    const cleanRel = rawName.replace(/\\/g, "/").replace(/^\/+/, "");
    if (!cleanRel || cleanRel.endsWith("/")) continue;
    const norm = normalize(cleanRel);
    if (isAbsolute(norm) || cleanRel.split("/").includes("..")) {
      throw new Error(`拒绝解压包含越界路径的条目: ${rawName}`);
    }

    if (zipBuf.readUInt32LE(localHeaderOffset) !== 0x04034b50) throw new Error("技能包 ZIP 本地文件头损坏");
    const lNameLen = zipBuf.readUInt16LE(localHeaderOffset + 26);
    const lExtraLen = zipBuf.readUInt16LE(localHeaderOffset + 28);
    const dataStart = localHeaderOffset + 30 + lNameLen + lExtraLen;
    const compSlice = zipBuf.subarray(dataStart, dataStart + compSize);

    let data;
    if (method === 0) {
      data = Buffer.from(compSlice);
    } else if (method === 8) {
      data = inflateRawSync(compSlice);
    } else {
      throw new Error(`不支持的 ZIP 压缩算法: ${method}`);
    }
    if (data.length !== uncompSize || crc32(data) !== expectedCrc) {
      throw new Error(`技能包文件校验失败 (CRC32 mismatch): ${cleanRel}`);
    }
    files.push({ relPath: cleanRel, data });
  }
  return files;
}

export async function performSelfUpdate(baseUrl, scriptMetaUrl, options = {}) {
  const before = await readLocalManifest(scriptMetaUrl);
  const scriptDir = dirname(fileURLToPath(scriptMetaUrl));
  const currentSkillDir = resolve(scriptDir, "..");
  const parentDir = resolve(currentSkillDir, "..");
  const syncCheckout = Boolean(options?.syncCheckout);

  const zipResp = await fetch(new URL("/api/skills/bundle.zip", baseUrl), {
    headers: { "cache-control": "no-cache" },
    signal: AbortSignal.timeout(60_000),
  });
  if (!zipResp.ok) {
    throw new Error(`拉取最新技能包失败: HTTP ${zipResp.status}`);
  }
  const zipBuf = Buffer.from(await zipResp.arrayBuffer());
  const entries = parseZipEntries(zipBuf);

  // Determine destination roots: if running inside an installed skills root, update it in-place;
  // if running from source repo (has skill-bundle.json), update ~/.agents/skills instead of dirtying repo!
  const isSourceRepo = existsSync(join(parentDir, "skill-bundle.json"));
  const targetRoots = new Set();
  if (!isSourceRepo) {
    targetRoots.add(parentDir);
  } else {
    targetRoots.add(join(homedir(), ".agents", "skills"));
    // Opt-in: refresh the checkout's own skills/ (deployment self-heal). Off by default to keep git clean.
    if (syncCheckout) targetRoots.add(parentDir);
  }
  const codexSkills = join(homedir(), ".codex", "skills");
  if (existsSync(join(codexSkills, "kernelscope-workbench"))) {
    targetRoots.add(codexSkills);
  }
  const agentsSkills = join(homedir(), ".agents", "skills");
  if (existsSync(join(agentsSkills, "kernelscope-workbench"))) {
    targetRoots.add(agentsSkills);
  }
  const geminiSkills = join(homedir(), ".gemini", "config", "skills");
  if (existsSync(join(geminiSkills, "kernelscope-workbench")) || existsSync(join(geminiSkills, "ascend-precision-guard"))) {
    targetRoots.add(geminiSkills);
  }

  let newManifest = null;
  const manifestEntry = entries.find(e => e.relPath === "manifest.json");
  if (manifestEntry) {
    try { newManifest = JSON.parse(manifestEntry.data.toString("utf8")); } catch {}
  }

  const updatedRoots = [];
  for (const destRoot of targetRoots) {
    await mkdir(destRoot, { recursive: true });
    const stageDir = join(destRoot, `.ks-update-${randomUUID().slice(0, 8)}`);
    await mkdir(stageDir, { recursive: true });
    try {
      for (const item of entries) {
        const outPath = join(stageDir, item.relPath);
        await mkdir(dirname(outPath), { recursive: true });
        await writeFile(outPath, item.data);
      }
      for (const skill of SKILL_NAMES) {
        const stagedSkill = join(stageDir, skill);
        if (!existsSync(stagedSkill)) continue;
        const finalSkill = join(destRoot, skill);
        await rm(finalSkill, { recursive: true, force: true });
        await cp(stagedSkill, finalSkill, { recursive: true });
      }
      if (process.platform !== "win32") {
        await chmod(join(destRoot, "st-infrascope-agent/scripts/st-cli.mjs"), 0o755).catch(() => {});
        await chmod(join(destRoot, "kernelscope-workbench/scripts/workbench.mjs"), 0o755).catch(() => {});
        await chmod(join(destRoot, "kernelscope-publish/scripts/publish.mjs"), 0o755).catch(() => {});
      }
      updatedRoots.push(destRoot);
    } finally {
      await rm(stageDir, { recursive: true, force: true }).catch(() => {});
    }
  }

  return {
    ok: true,
    previousVersion: before.version,
    previousHash: before.bundleHash,
    version: newManifest?.version ?? "0.0.1",
    bundleHash: newManifest?.bundleHash ?? null,
    changelog: newManifest?.changelog ?? "",
    syncCheckout,
    updatedRoots,
  };
}
