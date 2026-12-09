import createModule from "/wasm/edgebench.mjs";
let setup;
const ROUNDS=11, BATCH=5;
const get=async url=>{const r=await fetch(url);if(!r.ok) throw Error("读取失败 "+url);return r;};
async function prepare() {
  const base="/wasm/";
  const manifest=await (await get(base+"manifest.json")).json();
  const mod=await createModule({locateFile:name=>base+name});
  const raw=await Promise.all(["gate-fp32.bin","gate-q8.bin"].map(async name=>{
    const result=new Uint8Array(await (await get(base+name)).arrayBuffer());
    const digest=[...new Uint8Array(await crypto.subtle.digest("SHA-256",result))].map(v=>v.toString(16).padStart(2,"0")).join("");
    if(result.length!==manifest.files[name].bytes||digest!==manifest.files[name].sha256) throw Error("模型算子权重校验失败");
    return result;
  }));
  return {manifest,mod,raw};
}
const median=a=>[...a].sort((x,y)=>x-y)[Math.floor(a.length/2)];
function measure(fn) {
  fn();fn();
  const samples=[];
  for(let i=0;i<ROUNDS;i++){
    const start=performance.now();
    for(let j=0;j<BATCH;j++)fn();
    samples.push((performance.now()-start)/BATCH);
  }
  return samples;
}
async function benchmark(threads) {
  const {manifest,mod,raw}=await (setup??=prepare());
  const {rows,cols}=manifest;
  const pointers=[];
  const allocate=size=>{
    const address=mod._malloc(size);
    if(!address)throw Error("WASM 内存不足");
    pointers.push(address);
    return address;
  };
  try {
    const a=allocate(cols*4), fp=allocate(raw[0].length), q=allocate(raw[1].length);
    const out=allocate(rows*4), quant=allocate(rows*4);
    mod.HEAPU8.set(raw[0],fp);mod.HEAPU8.set(raw[1],q);
    const input=new Float32Array(cols);
    let seed=42;
    for(let i=0;i<cols;i++){seed=(Math.imul(seed,1664525)+1013904223)>>>0;input[i]=seed/2147483648-1;}
    mod.HEAPU8.set(new Uint8Array(input.buffer),a);
    const baseline=()=>mod._eb_scalar(a,fp,out,rows,cols);
    const accelerated=()=>{
      if(mod._eb_simd_q8(a,q,quant,rows,cols,threads)!==threads)throw Error("WASM 线程池未取得所需线程");
    };
    const baselineSamples=measure(baseline), quantSamples=measure(accelerated);
    const f=new Float32Array(mod.HEAPU8.buffer,out,rows), p=new Float32Array(mod.HEAPU8.buffer,quant,rows);
    let aa=0,bb=0,ab=0,maxAbs=0;
    for(let i=0;i<rows;i++){aa+=f[i]*f[i];bb+=p[i]*p[i];ab+=f[i]*p[i];maxAbs=Math.max(maxAbs,Math.abs(f[i]-p[i]));}
    const cosine=ab/Math.sqrt(aa*bb);
    if(!(cosine>0.995))throw Error("WASM 数值对齐失败");
    return {rows,cols,threads,baselineMs:median(baselineSamples),q8Ms:median(quantSamples),
      baselineSamples,quantSamples,cosine,maxAbs,isolated:self.crossOriginIsolated,
      shared:mod.HEAPU8.buffer instanceof SharedArrayBuffer,manifest};
  } finally {pointers.forEach(p=>mod._free(p));}
}
self.onmessage=async ({data})=>{
  try{self.postMessage({result:await benchmark(data.threads)});}
  catch(error){setup=null;self.postMessage({error:String(error.message??error)});}
};
