import {existsSync} from "node:fs";
const packed=new URL("../runtime/scripts/skill-report-client.mjs",import.meta.url);
export const {executeReport,compileAndUpload}=await import(existsSync(packed)?packed:new URL("../../../scripts/skill-report-client.mjs",import.meta.url));
import {fileURLToPath} from "node:url";
import {resolve} from "node:path";
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  try{process.stdout.write(await executeReport(process.argv.slice(2)));}
  catch(error){console.error(error.message);process.exitCode=error.exitCode||1;}
}
