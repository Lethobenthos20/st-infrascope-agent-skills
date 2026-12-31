#!/usr/bin/env node
/**
 * Unified `st` CLI for ST · InfraScope (v0.1.0)
 * Fast Agent-Native Data Plane (defaults to token-frugal Markdown; pass --json for structured JSON):
 *   st catalog [--json] [--url ...]
 *   st search <query> [--module radar|kernels|models] [--limit 20] [--json]
 *   st runs [--model <id>] [--hardware <hw>] [--phase P|D] [--keyword <kw>] [--annotated] [--limit 20] [--json]
 *   st inspect <uri_or_id> [--depth L1|L2] [--phase P|D] [--stage <name>] [--operator <op>] [--bound <b_type>] [--chapter <ch>] [--top 25] [--json]
 *   st compare <baseRun> <targetRun> [--phase P|D] [--stage <name>] [--top 20] [--json]
 *   st pack <topic_or_uri> [--json]
 *   st mcp [--remote <url>]
 *   st mcp-config [--url <origin>]
 * Collaboration & Ingest:
 *   st link --pr vllm-ascend#25101 --run <runId> [--metric-badge "ITL -14.2%"]
 *   st radar-sync
 *   st whoami | login | auto-publish --pr ... | publish-capture | map-capture | patch-rules ...
 */
import { spawn } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";

const [sub, ...rest] = process.argv.slice(2);
const __dirname = dirname(fileURLToPath(import.meta.url));
const repoRoot = join(__dirname, "..");
const DEFAULT_ST_ORIGIN = "http://100.105.32.131:8088/";
const workbenchScript = [
  join(repoRoot, "skills", "kernelscope-workbench", "scripts", "workbench.mjs"),
  join(repoRoot, "..", "kernelscope-workbench", "scripts", "workbench.mjs"),
  join(homedir(), ".agents", "skills", "kernelscope-workbench", "scripts", "workbench.mjs"),
].find((p) => existsSync(p)) || join(repoRoot, "skills", "kernelscope-workbench", "scripts", "workbench.mjs");
const mcpStdioScript = join(__dirname, "st-mcp-stdio.mts");

function loadSavedAuth() {
  const authFile = join(homedir(), ".kernelscope", "auth.json");
  if (!existsSync(authFile)) return null;
  try {
    return JSON.parse(readFileSync(authFile, "utf8"));
  } catch {
    return null;
  }
}

function resolveOriginAndToken(urlArg) {
  const saved = loadSavedAuth();
  const savedOrigin = String(saved?.stUrl || saved?.url || "").trim();
  const rawUrl =
    urlArg ||
    process.env.ST_URL ||
    process.env.KERNELSCOPE_URL ||
    savedOrigin ||
    DEFAULT_ST_ORIGIN;
  const origin = rawUrl.replace(/\/+$/, "");
  const token = process.env.ST_TOKEN || process.env.KERNELSCOPE_TOKEN || saved?.token || "";
  return { origin, token };
}

async function fetchAgentApi(pathname, queryObj, { urlArg, asJson = false } = {}) {
  const { origin, token } = resolveOriginAndToken(urlArg, { preferInfraScope: true });
  const qs = new URLSearchParams();
  for (const [k, v] of Object.entries(queryObj || {})) {
    if (v !== undefined && v !== null && v !== "") qs.set(k, String(v));
  }
  if (!asJson) qs.set("format", "md");
  const fullUrl = `${origin}${pathname}${qs.toString() ? `?${qs.toString()}` : ""}`;
  const res = await fetch(fullUrl, {
    headers: token ? { authorization: `Bearer ${token}` } : {},
  });
  if (!res.ok) {
    const errText = await res.text();
    console.error(`HTTP ${res.status}: ${errText}`);
    process.exit(1);
  }
  if (asJson) {
    console.log(JSON.stringify(await res.json(), null, 2));
  } else {
    console.log(await res.text());
  }
  process.exit(0);
}

if (!sub || sub === "--help" || sub === "-h" || sub === "help") {
  console.log(`ST · InfraScope Unified CLI (v0.1.0)

[1] Agent 极速全量数据查询（默认输出高信噪比 Markdown，加 --json 输出结构化 JSON）：
  st catalog                                     # [L0] 查看全平台模块、模型库、特性专题与最新快照目录
  st search <query> [--module radar|kernels|models] [--limit 20]
  st runs [--model <id>] [--hardware A3] [--phase D|P] [--keyword 128K] [--annotated] [--limit 20]
  st inspect <uri_or_id> [--depth L1|L2] [--phase D|P] [--stage QSA] [--chapter arch] [--top 25]
  st compare <baseRun> <targetRun> [--phase D|P] [--stage QSA] [--top 20]
  st pack <topic_or_uri>                         # 跨模块穿刺上下文一键打包（开源PR + AI解读 + 本机算子实测 + 缺口）
  st mcp [--remote http://127.0.0.1:8088]        # 启动本地 Stdio MCP Server
  st mcp-config [--url http://127.0.0.1:8088]    # 打印 Antigravity / Gemini CLI / Codex 的 MCP 配置

[2] 实测发布与跨模块互链：
  st link --pr <repo#num> --run <runId> [--metric-badge "<delta>"]
  st radar-sync
  st whoami | login | auto-publish [--pr <repo#num>] | publish-capture | map-capture | patch-rules ...`);
  process.exit(0);
}

if (sub === "catalog") {
  const { values } = parseArgs({
    args: rest,
    options: { url: { type: "string" }, json: { type: "boolean" } },
  });
  await fetchAgentApi("/api/agent/catalog", {}, { urlArg: values.url, asJson: Boolean(values.json) });
}

if (sub === "search") {
  const { values, positionals } = parseArgs({
    args: rest,
    allowPositionals: true,
    options: {
      url: { type: "string" },
      module: { type: "string" },
      limit: { type: "string" },
      json: { type: "boolean" },
    },
  });
  const q = positionals.join(" ").trim();
  await fetchAgentApi(
    "/api/agent/search",
    { q, module: values.module, limit: values.limit },
    { urlArg: values.url, asJson: Boolean(values.json) }
  );
}

if (sub === "runs") {
  const { values, positionals } = parseArgs({
    args: rest,
    allowPositionals: true,
    options: {
      url: { type: "string" },
      model: { type: "string" },
      hardware: { type: "string" },
      phase: { type: "string" },
      keyword: { type: "string" },
      annotated: { type: "boolean" },
      limit: { type: "string" },
      json: { type: "boolean" },
    },
  });
  const kw = values.keyword || positionals.join(" ").trim();
  await fetchAgentApi(
    "/api/agent/runs",
    {
      model: values.model,
      hardware: values.hardware,
      phase: values.phase,
      q: kw,
      annotated: values.annotated ? "1" : "",
      limit: values.limit,
    },
    { urlArg: values.url, asJson: Boolean(values.json) }
  );
}

if (sub === "inspect") {
  const { values, positionals } = parseArgs({
    args: rest,
    allowPositionals: true,
    options: {
      url: { type: "string" },
      depth: { type: "string" },
      phase: { type: "string" },
      stage: { type: "string" },
      operator: { type: "string" },
      bound: { type: "string" },
      chapter: { type: "string" },
      top: { type: "string" },
      json: { type: "boolean" },
    },
  });
  const uri = positionals[0];
  if (!uri) {
    console.error("Usage: st inspect <uri_or_id> [--depth L1|L2] [--stage ...] [--chapter ...]");
    process.exit(1);
  }
  await fetchAgentApi(
    "/api/agent/inspect",
    {
      uri,
      depth: values.depth || (values.stage || values.operator || values.bound || values.chapter ? "L2" : "L1"),
      phase: values.phase,
      stage: values.stage,
      operator: values.operator,
      bound: values.bound,
      chapter: values.chapter,
      top: values.top,
    },
    { urlArg: values.url, asJson: Boolean(values.json) }
  );
}

if (sub === "compare") {
  const { values, positionals } = parseArgs({
    args: rest,
    allowPositionals: true,
    options: {
      url: { type: "string" },
      phase: { type: "string" },
      stage: { type: "string" },
      top: { type: "string" },
      json: { type: "boolean" },
    },
  });
  const [baseRun, targetRun] = positionals;
  if (!baseRun || !targetRun) {
    console.error("Usage: st compare <baseRunId> <targetRunId> [--phase D|P] [--stage ...] [--top 20]");
    process.exit(1);
  }
  await fetchAgentApi(
    "/api/agent/compare",
    { base: baseRun, target: targetRun, phase: values.phase, stage: values.stage, top: values.top },
    { urlArg: values.url, asJson: Boolean(values.json) }
  );
}

if (sub === "pack") {
  const { values, positionals } = parseArgs({
    args: rest,
    allowPositionals: true,
    options: { url: { type: "string" }, json: { type: "boolean" } },
  });
  const topic = positionals.join(" ").trim();
  if (!topic) {
    console.error("Usage: st pack <topic_or_uri>");
    process.exit(1);
  }
  await fetchAgentApi("/api/agent/pack", { topic }, { urlArg: values.url, asJson: Boolean(values.json) });
}

if (sub === "mcp") {
  const { values } = parseArgs({
    args: rest,
    options: { remote: { type: "string" } },
  });
  const env = { ...process.env };
  if (values.remote) env.ST_REMOTE_URL = values.remote;
  const child = spawn(process.execPath, ["--import", "tsx", mcpStdioScript], {
    cwd: repoRoot,
    env,
    stdio: "inherit",
  });
  child.on("exit", (code) => process.exit(code ?? 0));
} else if (sub === "mcp-config") {
  const { values } = parseArgs({
    args: rest,
    options: { url: { type: "string" } },
  });
  const { origin } = resolveOriginAndToken(values.url);
  const mcpUrl = `${origin}/api/mcp`;
  console.log("# 1) Antigravity（写入 ~/.gemini/config/mcp_config.json）：");
  console.log(
    JSON.stringify(
      {
        mcpServers: {
          "st-infrascope": {
            url: mcpUrl,
          },
        },
      },
      null,
      2
    )
  );
  console.log("\n# 2) Gemini CLI（写入 ~/.gemini/settings.json，或直接运行：gemini mcp add --transport http st-infrascope " + mcpUrl + "）：");
  console.log(
    JSON.stringify(
      {
        mcpServers: {
          "st-infrascope": {
            httpUrl: mcpUrl,
          },
        },
      },
      null,
      2
    )
  );
  console.log("\n# 3) Codex（写入 ~/.codex/config.toml，或直接运行：codex mcp add st-infrascope --url " + mcpUrl + "）：");
  console.log(`[mcp_servers.st-infrascope]\nurl = "${mcpUrl}"`);
  console.log("\n# 4) 本机离线 Stdio 模式（直读 SQLite WAL，需在 st-infrascope 目录运行）：");
  console.log(
    JSON.stringify(
      {
        mcpServers: {
          "st-infrascope": {
            command: process.execPath,
            args: [join(repoRoot, "scripts", "st-cli.mjs"), "mcp"],
          },
        },
      },
      null,
      2
    )
  );
  process.exit(0);
} else if (sub === "link") {
  const { values } = parseArgs({
    args: rest,
    options: {
      url: { type: "string" },
      pr: { type: "string" },
      run: { type: "string" },
      "metric-badge": { type: "string" },
      note: { type: "string" },
    },
  });
  if (!values.pr || !values.run) {
    console.error("Usage: st link --pr <repo#num> --run <runId> [--metric-badge '...']");
    process.exit(1);
  }
  const { origin, token } = resolveOriginAndToken(values.url, { preferInfraScope: true });
  const res = await fetch(`${origin}/api/links`, {
    method: "POST",
    headers: {
      "content-type": "application/json",
      ...(token ? { authorization: `Bearer ${token}` } : {}),
    },
    body: JSON.stringify({
      srcUid: values.pr,
      dstUid: `ks_run:${values.run}`,
      metricBadge: values["metric-badge"] || "",
      note: values.note || "",
    }),
  });
  console.log(JSON.stringify(await res.json(), null, 2));
  process.exit(res.ok ? 0 : 1);
} else if (sub === "radar-sync") {
  const { values } = parseArgs({
    args: rest,
    options: { url: { type: "string" } },
  });
  const { origin, token } = resolveOriginAndToken(values.url, { preferInfraScope: true });
  const res = await fetch(`${origin}/api/radar/sync`, {
    method: "POST",
    headers: token ? { authorization: `Bearer ${token}` } : {},
  });
  console.log(JSON.stringify(await res.json(), null, 2));
  process.exit(res.ok ? 0 : 1);
} else {
  // Delegate all workbench commands (whoami, login, auto-publish --pr ..., publish-capture, etc.)
  const child = spawn(process.execPath, [workbenchScript, sub, ...rest], { stdio: "inherit" });
  child.on("exit", (code) => process.exit(code ?? 0));
}
