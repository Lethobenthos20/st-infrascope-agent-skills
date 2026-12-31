import {executeReport} from "./report.mjs";
import { createHash } from "node:crypto";
import { existsSync } from "node:fs";
import { mkdir, mkdtemp, readFile, readdir, writeFile } from "node:fs/promises";
import { join, dirname, resolve, basename } from "node:path";
import {tmpdir} from "node:os";


const readJson = async path => JSON.parse((await readFile(path,"utf8")).replace(/^\uFEFF/,""));
const writeJson = (path,value) => writeFile(path,JSON.stringify(value,null,2)+"\n");
const present = value => value !== undefined && value !== null && value !== "";
const compact = obj => Object.fromEntries(Object.entries(obj).filter(([,value])=>present(value)));

// Read only recorded launch settings. Executed scripts can contain credentials.
export async function extractManifest(meta, sourcePath, options={}) {
  let archive = dirname(resolve(sourcePath));
  for (let depth=0; depth<7 && !existsSync(join(archive,"source_info.json")); depth++) archive=dirname(archive);
  const infoPath=options["source-info"] || join(archive,"source_info.json");
  const info=existsSync(infoPath) || options["source-info"] ? await readJson(infoPath) : {};
  const script=options["executed-script"] || join(dirname(infoPath),"repro","run_"+meta.phase.toLowerCase()+".executed.sh");
  const launch=existsSync(script) || options["executed-script"] ? await readFile(script,"utf8") : "";
  const flag=name=>new RegExp("(?:^|\\s)--"+name+"(?:=|\\s+)([a-zA-Z0-9._-]+)").exec(launch)?.[1];
  const topology=Object.fromEntries(Object.entries({...compact({tp:flag("tensor-parallel-size"),dp:flag("data-parallel-size"),pp:flag("pipeline-parallel-size")}),...meta.parallel}).filter(([,v])=>present(v)).sort(([a],[b])=>a.localeCompare(b)));
  const wl=compact({input:meta.inputTokens??info.input_tokens,output:meta.outputTokens??info.output_tokens,concurrency:meta.concurrency??info.concurrency,prefixHitPct:meta.prefixHitPct??(Number.isFinite(info.repeated_prefix_fraction)?info.repeated_prefix_fraction*100:undefined)});
  const saved=meta.manifest??{};

  let summaryPath=options["aisbench-summary"];
  if (!summaryPath && existsSync(infoPath)) {
    const candidates=(await readdir(dirname(infoPath))).filter(n=>/^aisbench.*summary.*\.json$/i.test(n));
    if (candidates.length===1) summaryPath=join(dirname(infoPath),candidates[0]);
  }
  const summary=summaryPath ? await readJson(summaryPath) : {};
  const repeatAudit = Number.isInteger(summary.repeat_count) && Number.isInteger(summary.requests)
    && summary.requests > 0 && summary.repeat_count >= 0 && summary.repeat_count <= summary.requests;
  const verdict = saved.qualityVerdict ?? meta.qualityVerdict ?? summary.qualityVerdict ?? (repeatAudit ? {
    status: summary.repeat_count || Number(summary.counters?.["Failed Requests"]) > 0 ? "fail" : "pass",
    ruleVersion: "repeat-count/1",
    summary: summary.repeat_count + "/" + summary.requests + " 复读",
    evidenceRef: basename(summaryPath),
  } : {status:"unknown", ruleVersion:"unknown", summary:"历史未登记", evidenceRef:""});
  const manifest={modelId:meta.semanticModelId||meta.model,phase:meta.phase,hardware:meta.hardware||"unknown",
    topology:Object.entries(topology).map(([k,v])=>k.toUpperCase()+v).join("/") || "unknown",
    workloadBucket:meta.workloadBucket || Object.entries(wl).map(([k,v])=>k+"="+v).join("/") || "unknown",
    precision:meta.precision || flag("dtype") || "unknown",windowScope:meta.windowScope || (options.trimmed && meta.phase==="D"?"decode_step":"unknown"),
    ...saved,envSnapshot:{...compact({branch:info.branch,commit:info.head,mtp:meta.mtp,frameworkVersion:meta.frameworkVersion,quantization:flag("quantization")}),...saved.envSnapshot},qualityVerdict:verdict};
  const latency = summary.latency_ms ?? {};
  const counters = summary.counters ?? summary;
  const timingMetrics = summary.timingMetrics ?? compact({
    tpotMs: latency.TPOT?.Average,
    tpotP99Ms: latency.TPOT?.P99,
    ttftMs: latency.TTFT?.Average,
    ttftP99Ms: latency.TTFT?.P99,
    throughputTokensPerSecond: counters["Output Token Throughput"],
    throughputRequestsPerSecond: counters["Request Throughput"],
  });
  return {manifest, timingMetrics};
}

export function summarizeStructurePreflight(trusted, meta = {}) {
  const rows = trusted?.data?.rows ?? [];
  const ontology = trusted?.ontology ?? {};
  const structureMapper = ontology.structureMapper ?? null;
  const mainIds = new Set();
  const mtpIds = new Set();
  const byFamily = new Map();
  const tokenHistogram = new Map();
  let genericFallback = false;
  let unmappedComputeRows = 0;

  for (const r of rows) {
    if (r.layerType === "自动识别重复层块" || r.layerComplete === false) genericFallback = true;
    if (r.semantic !== false && r.category === "compute" && r.stage === "未映射") unmappedComputeRows++;
    if (r.layerId) {
      if (r.executionScope === "mtp") {
        mtpIds.add(r.layerId);
      } else if (r.executionScope === "main") {
        mainIds.add(r.layerId);
        const fam = (ontology.stageOwners && r.architectureStageId && ontology.stageOwners[r.architectureStageId])
          || (ontology.layerTypes && r.layerType && ontology.layerTypes[r.layerType])
          || r.layerType
          || "unknown";
        if (!byFamily.has(fam)) byFamily.set(fam, new Set());
        byFamily.get(fam).add(r.layerId);
      }
    }
    if (r.executionScope === "main" && /^(?:MatMul|QuantBatchMatmul)/.test(r.type || "")) {
      const inp = r.shape?.input ?? "";
      const m = /^"?(?:1,)?(\d+),(\d+);/.exec(inp);
      if (m) {
        const tok = Number(m[1]);
        if (Number.isInteger(tok) && tok > 0) tokenHistogram.set(tok, (tokenHistogram.get(tok) ?? 0) + 1);
      }
    }
  }

  if (structureMapper && rows.length > 0 && mainIds.size === 0) genericFallback = true;
  if (!structureMapper) genericFallback = false;

  let dominantRankTokens = null;
  let bestCount = 0;
  for (const [tok, cnt] of tokenHistogram) {
    if (cnt > bestCount) {
      bestCount = cnt;
      dominantRankTokens = tok;
    }
  }

  const mainLayersByFamily = Object.fromEntries([...byFamily.entries()].map(([k, s]) => [k, s.size]));
  const warnings = [];
  if (genericFallback) {
    warnings.push(
      `[WARN_STRUCTURE_FALLBACK] 模型 (${ontology.modelId || meta.model || "unknown"}) 已注册专属切层器 (${structureMapper})，但当前采集回退为通用重复层块 (${mainIds.size} 块)；请核查是否含未识别的融合边界算子或残缺周期窗口。`
    );
  }
  const pp = Number(meta?.parallel?.pp ?? 1);
  const declaredMtp = Number(meta?.mtp ?? 0);
  if (!genericFallback && meta?.phase === "D" && declaredMtp > 0 && pp === 1 && mtpIds.size !== declaredMtp) {
    warnings.push(
      `[WARN_MTP_COUNT] workload.json 声明 Decode MTP=${declaredMtp} (PP=1)，但实际切出 MTP 层数为 ${mtpIds.size}。`
    );
  }
  const runningReqs = Number(meta?.runningRequests ?? 0);
  const dp = Math.max(1, Number(meta?.parallel?.dp ?? 1));
  if (meta?.phase === "D" && runningReqs > 0 && dominantRankTokens !== null) {
    const expectedTokens = Math.round((runningReqs / dp) * (1 + Math.max(0, declaredMtp)));
    if (expectedTokens > 0 && Math.max(dominantRankTokens, expectedTokens) / Math.min(dominantRankTokens, expectedTokens) >= 2) {
      warnings.push(
        `[WARN_WORKLOAD_TOKENS] CSV 主干线性层实测本卡单步 Token 数 (${dominantRankTokens}) 与 workload.json 折算值 (${expectedTokens} = runningRequests/dp*(1+mtp)) 偏差 >= 2x；请核对活跃请求数或并行度是否误填。`
      );
    }
  }

  return {
    structureMapper,
    detectionMode: genericFallback ? "generic_fallback" : (structureMapper ? "model_mapper" : "generic"),
    genericFallback,
    mainLayerCount: mainIds.size,
    mtpLayerCount: mtpIds.size,
    mainLayersByFamily,
    unmappedComputeRows,
    dominantRankTokens,
    warnings,
  };
}

export async function prepareSemanticCapture(meta, sourcePath, bytes, options={}) {
  const digest=createHash("sha256").update(bytes).digest("hex");
  const out=options["semantic-out"]?join(resolve(options["semantic-out"]),digest):await mkdtemp(join(tmpdir(),"ks-semantic-"));
  await mkdir(out,{recursive:true});
  const input=join(out,basename(sourcePath));await writeFile(input,bytes);
  const metaPath=join(out,"workload.json");await writeJson(metaPath,meta);
  const args=["compile","--source",input,"--meta",metaPath,"--out",out];
  for(const key of ["ontology","rules","patch","analysis"])if(options[key])args.push("--"+key,resolve(options[key]));
  if(options.ordinal!==undefined)args.push("--ordinal",String(options.ordinal));
  await executeReport(args);
  const semanticIr=await readJson(join(out,"semantic-ir-"+meta.phase+".json"));
  const trusted=await readJson(join(out,"compiler-input.json"));
  const pack=trusted.phaseRules[meta.phase].rules;
  const threshold=Number(options["min-mapped-pct"]??pack.minMappedTimePct??95);
  if(!Number.isFinite(threshold)||threshold<0||threshold>100||semanticIr.coverage.mappedTimePct<threshold)throw Error("Semantic coverage threshold failed: "+semanticIr.coverage.mappedTimePct);
  const structurePreflight=summarizeStructurePreflight(trusted, meta);
  await writeJson(join(out,"structure-preflight.json"),structurePreflight);
  for(const w of structurePreflight.warnings)console.error(w);
  if(options["strict-structure"] && structurePreflight.genericFallback)throw Error(structurePreflight.warnings[0]);
  const extracted=await extractManifest({...meta,semanticModelId:trusted.ontology.modelId},sourcePath,options);
  await writeJson(join(out,"manifest.json"),extracted.manifest);
  return {...extracted,semanticIr,structurePreflight,rulePack:options.patch?pack:undefined,versionLabel:meta.version,role:meta.role||"profiling"};
}
