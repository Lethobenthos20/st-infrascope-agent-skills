import {execFile} from "node:child_process";
import {promisify} from "node:util";
import {existsSync} from "node:fs";
import {mkdir,readFile,writeFile,mkdtemp} from "node:fs/promises";
import {join,dirname,resolve} from "node:path";
import {tmpdir} from "node:os";
import {fileURLToPath} from "node:url";

const exec=promisify(execFile);
const installed=fileURLToPath(new URL("./report-cli.mjs",import.meta.url));
export async function executeReport(args){
  const loader=new URL("../node_modules/tsx/dist/loader.mjs",import.meta.url);
  const flags=existsSync(loader)?["--import",loader.href]:[];
  try{return (await exec(process.execPath,[...flags,installed,...args],{maxBuffer:8<<20})).stdout;}
  catch(cause){const error=Error(cause.stderr?.trim()||cause.message);error.exitCode=cause.code;if(cause.code===42)error.code="NEED_RULE_PATCH";throw error;}
}
export async function compileAndUpload(runId,request,{out,report,manifest,patch}={}){
  const folder=out?join(resolve(out),encodeURIComponent(runId)):await mkdtemp(join(tmpdir(),"ks-report-"));
  await mkdir(folder,{recursive:true});
  const inputPath=join(folder,"trusted-input.json");
  const base="/api/runs/"+encodeURIComponent(runId);
  async function getInput(){
    const response=await request(base+"/report?view=compiler-input");
    await writeFile(inputPath,Buffer.from(await response.arrayBuffer()));
  }
  await getInput();
  if(patch){
    await executeReport(["compile","--input",inputPath,"--out",folder,"--patch",resolve(patch)]);
    const updated=JSON.parse(await readFile(join(folder,"compiler-input.json"),"utf8"));
    const phases=Object.keys(updated.phaseRules),phase=phases.length===1?phases[0]:"PD";
    const packs=phases.map(p=>updated.phaseRules[p]);
    if(new Set(packs.map(entry=>entry.ruleSha256)).size!==1)throw Error("Selected capture has different phase rule packs; register each single-phase run with its reviewed rules");
    const manifest={modelId:updated.ontology.modelId,phase,hardware:updated.run.hardware||packs[0].rules.dialect,
      topology:"unknown",workloadBucket:updated.run.workload||"unknown",precision:"unknown",windowScope:"unknown",
      envSnapshot:{},qualityVerdict:{status:"unknown",ruleVersion:"unknown",summary:"未登记",evidenceRef:""}};
    await request("/api/exit-cases",{method:"POST",headers:{"content-type":"application/json"},
      body:JSON.stringify({runId,linkExistingCapture:true,versionLabel:updated.run.version||runId,manifest,rulePack:packs[0].rules})});
    await getInput();
  }
  await executeReport(["compile","--input",inputPath,"--out",folder,...(report?["--report",report,"--manifest",manifest??join(dirname(report),"capture.json")]:[])]);
  const form=new FormData();
  form.set("report",new Blob([await readFile(join(folder,"report.html"))],{type:"text/html"}),"report.html");
  form.set("manifest",new Blob([await readFile(join(folder,"capture.json"))],{type:"application/json"}),"capture.json");
  const result=await request("/api/agent-reports/"+encodeURIComponent(runId),{method:"POST",body:form});
  return result.json();
}
