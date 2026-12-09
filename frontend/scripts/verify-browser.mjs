import {chromium} from "playwright";
import assert from "node:assert/strict";
import {readFile,writeFile} from "node:fs/promises";
import path from "node:path";
import {fileURLToPath} from "node:url";

const project=fileURLToPath(new URL("../../",import.meta.url));
const port=process.env.EDGEBENCH_WEB_PORT??"3777";
const pageUrl="http://127.0.0.1:"+port+"/";
const chrome=process.env.EDGEBENCH_CHROME??"C:/Program Files/Google/Chrome/Application/chrome.exe";
const artifacts=path.join(project,"artifacts");
const browser=await chromium.launch({executablePath:chrome,headless:true});
try {
  const page=await browser.newPage({viewport:{width:1280,height:900},acceptDownloads:true});
  const faults=[];
  page.on("pageerror",e=>faults.push(e.message));
  const root=await page.goto(pageUrl);
  assert.equal(root.status(),200);
  const headers=await root.allHeaders();
  assert.equal(headers["cross-origin-opener-policy"],"same-origin");
  assert.equal(headers["cross-origin-embedder-policy"],"require-corp");
  assert.equal(await page.evaluate(()=>crossOriginIsolated),true);
  await page.getByText("本地指标已连接").waitFor();
  const health=await (await page.request.get(pageUrl+"api/site-health")).json();
  assert.equal(health.journal_mode,"wal");
  const datasets=(await (await page.request.get(pageUrl+"api/data")).json()).datasets;
  assert.equal(datasets.kernels.runs.length,72);
  assert.equal(datasets.roofline.points.length,72);
  assert.equal(datasets.kv.runs.length,3);
  assert.equal(datasets.fsm.summary.fsm.schema_valid,30);
  assert.equal(await page.request.post(pageUrl+"api/advice",{data:{run_id:"missing-run"}}).then(r=>r.status()),404);
  const measured=[];
  for(const t of [1,4]){
    await page.getByLabel("SIMD Q8 线程").selectOption(String(t));
    if(t===1){
      const asset=await page.request.get(pageUrl+"wasm/edgebench.wasm");
      assert.equal(asset.status(),200);
      assert.match(asset.headers()["content-type"],/application\/wasm/);
    }
    await page.getByRole("button",{name:"运行浏览器基准"}).click();
    await page.getByRole("button",{name:"运行浏览器基准"}).waitFor({timeout:90000});
    const [download]=await Promise.all([page.waitForEvent("download"),page.getByRole("button",{name:"导出本次结果"}).click()]);
    const run=JSON.parse(await readFile(await download.path(),"utf8"));
    assert.equal(run.threads,t);
    assert.equal(run.isolated,true);
    assert.equal(run.shared,true);
    assert.equal(run.baselineSamples.length,11);
    assert.equal(run.quantSamples.length,11);
    assert.ok(run.cosine>0.995);
    assert.ok(run.baselineMs>0&&run.q8Ms>0);
    measured.push(run);
  }
  await page.locator("#native").getByRole("combobox",{name:/阶段/}).selectOption("128");
  await page.getByRole("button",{name:/v3 AVX2/}).click();
  await page.getByRole("button",{name:"解读当前运行"}).click();
  await page.getByTestId("advice").waitFor();
  await page.getByRole("button",{name:"解读当前运行"}).click();
  await page.getByText(/缓存命中/).waitFor();
  for(const width of [1280,390,320]){
    await page.setViewportSize({width,height:900});
    assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),width);
  }
  await page.setViewportSize({width:1280,height:900});
  await page.evaluate(()=>scrollTo(0,0));
  await page.screenshot({path:path.join(artifacts,"phase4-ui.png"),fullPage:true});
  assert.deepEqual(faults,[]);
  const {manifest}=measured[0];
  const evidence={timestamp_utc:new Date().toISOString(),git_commit:manifest.git_commit,host_cpu_model:manifest.host_cpu_model,
    compiler_or_runtime_version:manifest.compiler_or_runtime_version,build_flags:manifest.build_flags,
    browser_version:browser.version(),url:pageUrl,headers,wasm_sha256:manifest.files["edgebench.wasm"].sha256,
    cross_origin_isolated:true,sqlite_journal_mode:health.journal_mode,api_artifacts:health.artifacts,advisor_cache_hit:true,
    tested_widths:[1280,390,320],runs:measured};
  await writeFile(path.join(artifacts,"wasm_browser.json"),JSON.stringify(evidence,null,2)+"\n");
  console.log(JSON.stringify(measured.map(r=>({threads:r.threads,fp32_ms:r.baselineMs,q8_ms:r.q8Ms,cosine:r.cosine}))));
}finally{await browser.close();}
