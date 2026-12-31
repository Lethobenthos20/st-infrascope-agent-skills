#!/usr/bin/env node
import { readFile, readdir, stat, writeFile, mkdir } from "node:fs/promises";
import { existsSync } from "node:fs";
import {compileAndUpload} from "./report.mjs";
import http from "node:http";
import https from "node:https";
import { homedir, hostname } from "node:os";
import { basename, join } from "node:path";
import { spawn } from "node:child_process";

const DEFAULT_URL = process.env.KERNELSCOPE_URL || "http://100.105.32.131:8088";
const AUTH_DIR = join(homedir(), ".kernelscope");
const AUTH_FILE = join(AUTH_DIR, "auth.json");

function parseArgs(argv) {
  const args = { _: [] };
  for (let i = 0; i < argv.length; i++) {
    const token = argv[i];
    if (token.startsWith("--")) {
      const key = token.slice(2);
      const next = argv[i + 1];
      if (!next || next.startsWith("--")) args[key] = true;
      else {
        args[key] = next;
        i++;
      }
    } else {
      args._.push(token);
    }
  }
  return args;
}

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

function tryOpenBrowser(url) {
  try {
    if (process.platform === "win32") {
      spawn("cmd", ["/c", "start", "", url], { detached: true, stdio: "ignore" }).unref();
    } else if (process.platform === "darwin") {
      spawn("open", [url], { detached: true, stdio: "ignore" }).unref();
    } else {
      spawn("xdg-open", [url], { detached: true, stdio: "ignore" }).unref();
    }
  } catch {}
}

function httpRequest(targetUrl, { method = "GET", headers = {}, body = null } = {}) {
  return new Promise((resolve, reject) => {
    const url = new URL(targetUrl);
    const transport = url.protocol === "https:" ? https : http;
    const req = transport.request(
      {
        hostname: url.hostname,
        port: url.port || (url.protocol === "https:" ? 443 : 80),
        path: url.pathname + url.search,
        method,
        headers,
      },
      (res) => {
        const chunks = [];
        res.on("data", (c) => chunks.push(c));
        res.on("end", () => {
          const text = Buffer.concat(chunks).toString("utf8");
          let json = {};
          try {
            json = JSON.parse(text);
          } catch {
            json = { error: text };
          }
          resolve({ status: res.statusCode || 500, body: json });
        });
      }
    );
    req.on("error", reject);
    if (body) req.write(body);
    req.end();
  });
}

async function apiJson(url, options) {
  const res = await httpRequest(url, options);
  if (res.status < 200 || res.status >= 300) {
    throw new Error(res.body?.error || `HTTP ${res.status}`);
  }
  return res.body;
}

async function requireToken(args) {
  const auth = await loadAuth();
  const baseUrl = String(args.url || auth?.url || DEFAULT_URL).replace(/\/+$/, "");
  const token = process.env.KERNELSCOPE_TOKEN || auth?.token;
  if (!token) {
    throw new Error("未检测到本地授权凭证，请先运行: node publish.mjs login");
  }
  return { baseUrl, token };
}

async function loginCommand(args) {
  const baseUrl = String(args.url || DEFAULT_URL).replace(/\/+$/, "");
  if (args.code) {
    const res = await httpRequest(`${baseUrl}/api/auth/cli?code=${encodeURIComponent(String(args.code).trim())}`);
    const data = res.body || {};
    if (res.status !== 200 || data.status !== "approved" || !data.token) {
      throw new Error(data.error || "授权口令无效、未批准或已使用，请在网页端重新生成");
    }
    await saveAuth({ url: baseUrl, token: data.token, session: data.session, updatedAt: new Date().toISOString() });
    console.log(`口令授权成功：${data.session.name} (${data.session.account}) [${data.session.role}] -> ${baseUrl}`);
    console.log(`凭证已缓存至：${AUTH_FILE}`);
    return;
  }
  if (args.account && args.password) {
    const res = await apiJson(`${baseUrl}/api/auth/cli`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ action: "login", account: args.account, password: args.password }),
    });
    await saveAuth({ url: baseUrl, token: res.token, session: res.session, updatedAt: new Date().toISOString() });
    console.log(`登录成功：${res.session.name} (${res.session.account}) [${res.session.role}]`);
    console.log(`凭证已缓存至：${AUTH_FILE}`);
    return;
  }

  const started = await apiJson(`${baseUrl}/api/auth/cli`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ action: "start", deviceName: hostname() }),
  });
  const authUrl = `${baseUrl}${started.authUrlPath}`;
  console.log(`请在浏览器打开以下链接完成一次授权：\n  ${authUrl}\n`);
  tryOpenBrowser(authUrl);

  const deadline = Date.now() + 10 * 60 * 1000;
  while (Date.now() < deadline) {
    await new Promise((r) => setTimeout(r, 1500));
    const res = await httpRequest(`${baseUrl}/api/auth/cli?code=${encodeURIComponent(started.code)}`);
    const data = res.body || {};
    if (res.status === 200 && data.status === "approved") {
      await saveAuth({ url: baseUrl, token: data.token, session: data.session, updatedAt: new Date().toISOString() });
      console.log(`授权成功：${data.session.name} (${data.session.account}) [${data.session.role}]`);
      console.log(`凭证已缓存至：${AUTH_FILE}`);
      return;
    }
    if (res.status >= 400 && data.status !== "pending") {
      throw new Error(data.error || "授权失败或已过期");
    }
  }
  throw new Error("等待浏览器授权超时，请重试");
}

async function whoamiCommand(args) {
  const auth = await loadAuth();
  const baseUrl = String(args.url || auth?.url || DEFAULT_URL).replace(/\/+$/, "");
  const token = process.env.KERNELSCOPE_TOKEN || auth?.token;
  if (!token) {
    console.log("当前未登录（浏览者模式）。请运行: node publish.mjs login");
    process.exitCode = 1;
    return;
  }
  const res = await apiJson(`${baseUrl}/api/auth/session`, {
    headers: { authorization: `Bearer ${token}` },
  });
  if (res.session?.role === "viewer") {
    console.log("本地凭证已失效，请重新运行: node publish.mjs login");
    process.exitCode = 1;
    return;
  }
  console.log(`已登录：${res.session.name} (${res.session.account}) [${res.session.role}] -> ${baseUrl}`);
}

function buildMultipart(fields, fileField) {
  const boundary = `----KernelScopeBoundary${Date.now().toString(16)}${Math.random().toString(16).slice(2, 8)}`;
  const parts = [];
  for (const [name, value] of Object.entries(fields)) {
    if (value === undefined || value === null || value === "") continue;
    parts.push(Buffer.from(`--${boundary}\r\nContent-Disposition: form-data; name="${name}"\r\n\r\n${value}\r\n`, "utf8"));
  }
  parts.push(
    Buffer.from(
      `--${boundary}\r\nContent-Disposition: form-data; name="file"; filename="${fileField.filename}"\r\nContent-Type: application/octet-stream\r\n\r\n`,
      "utf8"
    )
  );
  parts.push(fileField.bytes);
  parts.push(Buffer.from(`\r\n--${boundary}--\r\n`, "utf8"));
  return { boundary, body: Buffer.concat(parts) };
}

async function attachCompiled(baseUrl,token,runId,options={}){
  const request=async(path,options={})=>{
    const response=await fetch(new URL(path,baseUrl),{...options,headers:{authorization:"Bearer "+token,...options.headers},redirect:"error"});
    if(!response.ok)throw Error("Report HTTP "+response.status+": "+(await response.text()).slice(0,350));
    return response;
  };
  try {return await compileAndUpload(runId,request,options);}
  catch(error){
    if(error.code==="NEED_RULE_PATCH")error.message+="\n复核后执行 node scripts/publish.mjs attach --url "+baseUrl+" --run "+runId+" --patch <rule-patch.json>";
    throw error;
  }
}
async function uploadSingleFile({ baseUrl, token, filePath, modelId, version, kind, phase, hardware, workload, rank, title, patch, out }) {
  const bytes = await readFile(filePath);
  const fields = {
    modelId,
    version,
    title,
    hardware,
    workload,
    rank,
    phase: kind === "capture" ? phase : undefined,
  };
  const { boundary, body } = buildMultipart(fields, { filename: basename(filePath), bytes });
  const endpoint = kind === "capture" ? "/api/captures" : "/api/runs";
  const result = await apiJson(`${baseUrl}${endpoint}`, {
    method: "POST",
    headers: {
      authorization: `Bearer ${token}`,
      "content-type": `multipart/form-data; boundary=${boundary}`,
      "content-length": String(body.length),
    },
    body,
  });
  await attachCompiled(baseUrl,token,result.run.id,{patch,out});
  return result.run;
}

async function uploadCommand(args) {
  const { baseUrl, token } = await requireToken(args);
  const filePath = args.file;
  const version = args.version;
  if (!filePath || !version) {
    throw new Error("用法: node publish.mjs upload --file <文件路径> --version <版本名称> [--kind capture|folded] [--phase D|P] [--hardware A3] [--workload ...] [--rank 0] [--model <id>]");
  }
  const kind = args.kind || (/\.xlsx$/i.test(filePath) && !args.phase ? "folded" : "capture");
  const run = await uploadSingleFile({
    baseUrl,
    token,
    filePath,patch:args.patch,out:args.out,
    modelId: String(args.model || "qwen38-next"),
    version: String(version),
    kind,
    phase: String(args.phase || "D"),
    hardware: args.hardware ? String(args.hardware) : undefined,
    workload: args.workload ? String(args.workload) : undefined,
    rank: args.rank !== undefined ? String(args.rank) : undefined,
  });
  console.log(`上传成功！`);
  console.log(`runId: ${run.id}`);
  console.log(`标题: ${run.title}`);
  console.log(`工作台链接: ${baseUrl}/?model=${encodeURIComponent(run.modelId)}&run=${encodeURIComponent(run.id)}`);
}

async function scanDirCommand(args) {
  const auth = await loadAuth();
  const baseUrl = String(args.url || auth?.url || DEFAULT_URL).replace(/\/+$/, "");
  const dir = String(args.dir || "");
  const headers = auth?.token ? { authorization: `Bearer ${auth.token}` } : {};
  const scanned = await apiJson(`${baseUrl}/api/captures/local-batch?dir=${encodeURIComponent(dir)}`, { headers });
  console.log(JSON.stringify(scanned, null, 2));
}

async function ingestDirCommand(args) {
  const { baseUrl, token } = await requireToken(args);
  const dir = args.dir;
  if (!dir) {
    throw new Error("用法: node publish.mjs ingest-dir --dir <归档目录> [--version <版本名称>] [--phase P|D] [--model <id>] [--hardware A3] [--workload ...] [--dedupe-pp]");
  }
  const scanned = await apiJson(`${baseUrl}/api/captures/local-batch?dir=${encodeURIComponent(dir)}`, {
    headers: { authorization: `Bearer ${token}` },
  });
  const version = String(args.version || scanned.suggestedVersion || basename(String(dir)));
  const phase = String(args.phase || scanned.suggestedPhase || "P");
  const modelId = String(args.model || "qwen38-next");
  const payload = JSON.stringify({
    modelId,
    version,
    phase,
    hardware: args.hardware !== undefined ? String(args.hardware) : (scanned.suggestedHardware || ""),
    workload: args.workload !== undefined ? String(args.workload) : (scanned.suggestedWorkload || ""),
    directory: scanned.currentDir || String(dir),
    dedupePp: Boolean(args["dedupe-pp"]),
    alignCycles: true,
    autoGroup: true,
  });
  const res = await apiJson(`${baseUrl}/api/captures/local-batch`, {
    method: "POST",
    headers: {
      authorization: `Bearer ${token}`,
      "content-type": "application/json",
      "content-length": String(Buffer.byteLength(payload)),
    },
    body: payload,
  });
  for(const run of res.runs??[])await attachCompiled(baseUrl,token,run.id,{out:args.out});
  const firstRun = res.runs?.[0];
  console.log(`归档目录零拷贝导入完成：共 ${res.runs.length} 个 Rank，耗时 ${(res.elapsedMs / 1000).toFixed(2)}s`);
  if (res.alignedOrdinal !== null && res.alignedOrdinal !== undefined) {
    console.log(`跨 Rank 对齐稳态周期序号: #${res.alignedOrdinal + 1} (公共稳态块数: ${res.commonSteadyCount})`);
  }
  for (const r of res.runs) {
    console.log(`  - [${r.rank}] runId=${r.id} (${r.rowCount} rows)`);
  }
  if (firstRun) {
    console.log(`工作台直达链接: ${baseUrl}/?model=${encodeURIComponent(modelId)}&run=${encodeURIComponent(firstRun.id)}`);
  }
}

function inferLocalRankLabel(folderOrFile, idx) {
  const pp = /(?:^|[_\-\s/])pp(\d+)/i.exec(folderOrFile);
  if (pp) {
    const tp = /(?:^|[_\-\s/])tp(\d+)/i.exec(folderOrFile);
    const pcp = /(?:^|[_\-\s/])pcp(\d+)/i.exec(folderOrFile);
    const dcp = /(?:^|[_\-\s/])dcp(\d+)/i.exec(folderOrFile);
    return `PP${pp[1]}/TP${tp ? tp[1] : "0"}${pcp ? `/PCP${pcp[1]}` : ""}${dcp ? `/DCP${dcp[1]}` : ""}`;
  }
  const rk = /(?:^|[_\-\s/])rank[_\-]?(\d+)/i.exec(folderOrFile);
  if (rk) return `rank ${rk[1]}`;
  return `rank ${idx}`;
}

async function findLocalCsvs(rootDir, maxDepth = 4) {
  const list = [];
  async function walk(cur, depth) {
    if (depth > maxDepth) return;
    const entries = await readdir(cur, { withFileTypes: true }).catch(() => []);
    const outEntry = entries.find(e => e.isDirectory() && e.name === "ASCEND_PROFILER_OUTPUT");
    if (outEntry) {
      const outDir = join(cur, "ASCEND_PROFILER_OUTPUT");
      const files = await readdir(outDir).catch(() => []);
      const csv = files.find(f => /^kernel_details\.csv$/i.test(f)) ?? files.find(f => /^kernel[_ ]details.*\.csv$/i.test(f));
      if (csv) list.push({ labelSource: basename(cur), filePath: join(outDir, csv) });
      return;
    }
    for (const e of entries) {
      if (e.isFile() && /^kernel[_ ]details.*\.csv$/i.test(e.name)) {
        list.push({ labelSource: `${basename(cur)}_${e.name}`, filePath: join(cur, e.name) });
      } else if (e.isDirectory() && !e.isSymbolicLink() && !["FRAMEWORK", "logs"].includes(e.name) && !e.name.startsWith("PROF_")) {
        await walk(join(cur, e.name), depth + 1);
      }
    }
  }
  await walk(rootDir, 0);
  return list;
}

async function uploadBatchCommand(args) {
  const { baseUrl, token } = await requireToken(args);
  const dir = args.dir;
  const version = args.version;
  if (!dir || !version) {
    throw new Error("用法: node publish.mjs upload-batch --dir <本地目录> --version <版本名称> [--phase P|D] [--model <id>] [--hardware A3] [--workload ...]");
  }
  const discovered = await findLocalCsvs(String(dir));
  if (!discovered.length) throw new Error(`目录中未找到 kernel_details CSV: ${dir}`);
  const items = discovered.map((d, idx) => ({ ...d, rank: inferLocalRankLabel(d.labelSource, idx) }));
  items.sort((a, b) => a.rank.localeCompare(b.rank, undefined, { numeric: true }));

  const modelId = String(args.model || "qwen38-next");
  const phase = String(args.phase || "P");
  const t0 = performance.now();
  const created = new Array(items.length);
  let cursor = 0;
  const workers = Array.from({ length: Math.min(4, items.length) }, async () => {
    while (cursor < items.length) {
      const i = cursor++;
      const it = items[i];
      created[i] = await uploadSingleFile({
        baseUrl,
        token,
        filePath: it.filePath,out:args.out,
        modelId,
        version: String(version),
        kind: "capture",
        phase,
        hardware: args.hardware ? String(args.hardware) : undefined,
        workload: args.workload ? String(args.workload) : undefined,
        rank: it.rank,
        title: items.length > 1 ? `${version} · ${phase} · ${it.rank}` : String(version),
      });
      console.log(`  [${i + 1}/${items.length}] 已上传 ${it.rank} -> ${created[i].id}`);
    }
  });
  await Promise.all(workers);

  if (created.length >= 2) {
    const groupBody = JSON.stringify({ ranks: created.map(r => ({ id: r.id, rank: r.rank })) });
    await apiJson(`${baseUrl}/api/full-report-groups`, {
      method: "POST",
      headers: {
        authorization: `Bearer ${token}`,
        "content-type": "application/json",
        "content-length": String(Buffer.byteLength(groupBody)),
      },
      body: groupBody,
    });
  }
  console.log(`批量并行上传完成：${created.length} 个 Rank，耗时 ${((performance.now() - t0) / 1000).toFixed(2)}s`);
  console.log(`工作台直达链接: ${baseUrl}/?model=${encodeURIComponent(modelId)}&run=${encodeURIComponent(created[0].id)}`);
}

async function groupRunsCommand(args) {
  const { baseUrl, token } = await requireToken(args);
  if (!args.runs) throw new Error("用法: node publish.mjs group-runs --runs <id1:rank1,id2:rank2,...>");
  const ranks = String(args.runs).split(",").map(s => {
    const idx = s.indexOf(":");
    if (idx <= 0) throw new Error("--runs 项格式应为 runId:rankLabel");
    return { id: s.slice(0, idx).trim(), rank: s.slice(idx + 1).trim() };
  });
  const payload = JSON.stringify({ ranks });
  const res = await apiJson(`${baseUrl}/api/full-report-groups`, {
    method: "POST",
    headers: {
      authorization: `Bearer ${token}`,
      "content-type": "application/json",
      "content-length": String(Buffer.byteLength(payload)),
    },
    body: payload,
  });
  console.log(JSON.stringify(res, null, 2));
}

const args = parseArgs(process.argv.slice(2));
const cmd = args._[0];

(async () => {
  if (cmd === "login") await loginCommand(args);
  else if (cmd === "whoami") await whoamiCommand(args);
  else if (cmd === "upload") await uploadCommand(args);
  else if (cmd === "scan-dir") await scanDirCommand(args);
  else if (cmd === "ingest-dir") await ingestDirCommand(args);
  else if(cmd==="attach"){
    if(!args.run)throw Error("--run is required");
    const {baseUrl,token}=await requireToken(args);
    await attachCompiled(baseUrl,token,args.run,{patch:args.patch,out:args.out});
    console.log("runId: "+args.run);
  }
  else if (cmd === "upload-batch") await uploadBatchCommand(args);
  else if (cmd === "group-runs") await groupRunsCommand(args);
  else {
    console.log("用法:");
    console.log("  node publish.mjs login [--account <工号> --password <密码>] [--url http://100.105.32.131:8088]");
    console.log("  node publish.mjs whoami");
    console.log("  node publish.mjs scan-dir --dir <服务器归档子路径>");
    console.log("  node publish.mjs ingest-dir --dir <服务器归档子路径> [--version <版本名>] [--phase P|D] [--model <id>] [--dedupe-pp]");
    console.log("  node publish.mjs upload-batch --dir <本地多卡目录> --version <版本名> [--phase P|D] [--model <id>]");
    console.log("  node publish.mjs upload --file <路径> --version <版本名称> [--kind capture|folded] [--phase D|P] [--hardware A3] [--workload ...] [--rank 0] [--model <id>]");
    console.log("  node publish.mjs group-runs --runs <id1:rank1,id2:rank2,...>");
    process.exitCode = cmd ? 1 : 0;
  }
})().catch((err) => {
  console.error(`错误: ${err.message}`);
  process.exitCode = err.exitCode || 1;
});
