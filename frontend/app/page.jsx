"use client";
import {useEffect,useRef,useState} from "react";
import Experiments from "./experiments";

const fmt=(v,d=2)=>Number.isFinite(v)?v.toFixed(d):"—";
const levels={v0:"v0 朴素 FP32",v1:"v1 循环重排",v2:"v2 Cache 分块",v3:"v3 AVX2/FMA",v4_q8:"v4 Q8",v4_q4:"v4 Q4"};
function Roofline({data,active}) {
  const canvas=useRef(null);
  useEffect(()=>{
    const element=canvas.current;
    if(!data||!element)return;
    const draw=()=>{
      const w=element.clientWidth,h=element.clientHeight;
      if(!w||!h)return;
      const px=devicePixelRatio||1;
      element.width=w*px;element.height=h*px;
      const ctx=element.getContext("2d");
      ctx.scale(px,px);
      const margin={left:55,right:16,top:20,bottom:42};
      const lo=-4,high=8,lowY=-3,highY=10;
      const x=v=>margin.left+(Math.log2(Math.max(v,2**lo))-lo)/(high-lo)*(w-margin.left-margin.right);
      const y=v=>h-margin.bottom-(Math.log2(Math.max(v,2**lowY))-lowY)/(highY-lowY)*(h-margin.top-margin.bottom);
      const grid="#dce4e2", soft="#546663", accent="#007966";
      ctx.font="11px ui-monospace,monospace";
      ctx.textAlign="center";
      for(const v of [.125,.5,2,8,32,128]){
        ctx.beginPath();ctx.strokeStyle=grid;ctx.moveTo(x(v),margin.top);ctx.lineTo(x(v),h-margin.bottom);ctx.stroke();
        ctx.fillStyle=soft;ctx.fillText(v,x(v),h-margin.bottom+16);
      }
      ctx.textAlign="right";
      for(const v of [.25,1,4,16,64,256,1024]){
        ctx.beginPath();ctx.strokeStyle=grid;ctx.moveTo(margin.left,y(v));ctx.lineTo(w-margin.right,y(v));ctx.stroke();
        ctx.fillStyle=soft;ctx.fillText(v,margin.left-8,y(v)+4);
      }
      for(const row of data.ceilings){
        if(!row.fma_gflops)continue;
        const knee=row.fma_gflops/row.stream_gb_s;
        ctx.beginPath();ctx.strokeStyle=row.threads===4?accent:"#708683";ctx.lineWidth=2;
        ctx.setLineDash(row.threads===4?[]:[5,4]);
        ctx.moveTo(x(2**lo),y(row.stream_gb_s*2**lo));ctx.lineTo(x(knee),y(row.fma_gflops));ctx.lineTo(x(2**high),y(row.fma_gflops));ctx.stroke();
      }
      ctx.setLineDash([]);
      for(const p of data.points){
        const selected=active?.tensor===p.tensor&&active?.kernel===p.kernel&&active?.m===p.m&&active?.threads===p.threads;
        ctx.beginPath();ctx.fillStyle=selected?accent:"#6b837e80";ctx.arc(x(p.arithmetic_intensity_estimate),y(p.equivalent_gflops),selected?5:2.7,0,Math.PI*2);ctx.fill();
        if(selected){ctx.strokeStyle="#12302a";ctx.lineWidth=1;ctx.stroke();}
      }
      ctx.fillStyle=soft;ctx.textAlign="left";ctx.fillText("GFLOP/s",5,12);
      ctx.textAlign="center";ctx.fillText("算术强度 · FLOP/Byte",(w+margin.left-margin.right)/2,h-6);
    };
    const observer=new ResizeObserver(draw);observer.observe(element);draw();return ()=>observer.disconnect();
  },[data,active]);
  return <canvas ref={canvas} className="chart" aria-label="CPU Roofline 双对数图，包含实测带宽、算力上界与算子点" role="img"/>;
}

function save(value) {
  const url=URL.createObjectURL(new Blob([JSON.stringify(value,null,2)],{type:"application/json"}));
  const a=document.createElement("a");a.href=url;a.download="edgebench-browser-run.json";a.click();
  setTimeout(()=>URL.revokeObjectURL(url),500);
}

export default function Page() {
  const [site,setSite]=useState({kind:"loading"});
  const [iso,setIso]=useState(null);
  const [threads,setThreads]=useState(4);
  const [result,setResult]=useState(null);
  const [runState,setRunState]=useState("idle");
  const [runError,setRunError]=useState("");
  const [nativeThreads,setNativeThreads]=useState(4);
  const [m,setM]=useState(1);
  const [kernel,setKernel]=useState("v4_q8");
  const [advice,setAdvice]=useState(null);
  const [adviceState,setAdviceState]=useState("");
  const worker=useRef(null);
  useEffect(()=>{
    const controller=new AbortController();
    setIso(window.crossOriginIsolated);
    fetch("/api/data",{signal:controller.signal})
      .then(r=>{if(!r.ok)throw Error();return r.json();})
      .then(data=>setSite({kind:"ready",...data}))
      .catch(()=>{if(!controller.signal.aborted)setSite({kind:"failed"});});
    return ()=>{controller.abort();worker.current?.terminate();worker.current=null;};
  },[]);
  useEffect(()=>{setAdvice(null);setAdviceState("");},[nativeThreads,m,kernel]);
  const data=site.datasets;
  const gate=data?.kernels.runs.filter(r=>r.tensor.endsWith("gate_proj.weight")&&r.threads===nativeThreads&&r.m===m)??[];
  const chosen=gate.find(r=>r.kernel===kernel);
  const peak=Math.max(1,...gate.map(r=>r.speedup_vs_v0));
  const workerFailed=msg=>{setRunError(msg);setRunState("error");worker.current?.terminate();worker.current=null;};
  function run() {
    if(!iso||runState==="running")return;
    setRunError("");setRunState("running");
    if(!worker.current){
      worker.current=new Worker("/bench-worker.mjs",{type:"module"});
      worker.current.onerror=e=>workerFailed(e.message||"计算 Worker 启动失败");
      worker.current.onmessage=({data})=>{
        if(data.error){workerFailed(data.error);return;}
        setResult({...data.result,timestampUtc:new Date().toISOString()});
        setRunState("done");
      };
    }
    worker.current.postMessage({threads});
  }
  async function explain() {
    if(!chosen)return;
    const id=chosen.run_id;
    setAdviceState("读取中");setAdvice(null);
    try{
      const response=await fetch("/api/advice",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({run_id:id})});
      if(!response.ok)throw Error();
      const value=await response.json();setAdvice(value);setAdviceState("");
    }catch{setAdviceState("顾问接口暂时不可用");}
  }
  return <div className="shell">
    <aside className="rail">
      <a className="brand" href="#run"><span className="logo" aria-hidden="true"><i></i><i></i><i></i></span>EdgeBench<span>Core</span></a>
      <nav aria-label="页面导航"><a href="#run">浏览器实跑</a><a href="#native">CPU Roofline</a><a href="#kv">KV 缓存</a><a href="#fsm">约束解码</a><a href="#quantization">整模型量化</a><a href="#fsm-ablation">字段顺序</a><a href="#system-one">System One</a></nav>
      <div className="rail-state" data-testid="api-state"><i className={site.kind==="ready"?"online":""}></i>{site.kind==="ready"?"本地指标已连接":site.kind==="failed"?"本地指标不可用":"正在连接指标服务"}</div>
    </aside>
    <main>
      <section id="run" className="run pane">
        <div className="headline"><div><h1>内核实验台</h1><p>在本机浏览器运行同一层 SmolLM2 权重，比较朴素 FP32 与 SIMD Q8。</p></div>
          <span className="tag" data-testid="isolation">{iso===null?"环境检测中":iso?"跨源隔离已启用":"跨源隔离未启用"}</span>
        </div>
        <div className="controls">
          <label>SIMD Q8 线程<select value={threads} disabled={runState==="running"} onChange={e=>setThreads(+e.target.value)}><option value={1}>1 线程</option><option value={4}>4 线程</option></select></label>
          <button onClick={run} disabled={!iso||runState==="running"}>{runState==="running"?"正在运行":"运行浏览器基准"}</button>
          {result&&<button className="secondary" onClick={()=>save(result)}>导出本次结果</button>}
        </div>
        <p className="run-note">每种内核预热 2 次，再实测 11 组，每组 5 次。计入 C++ 调用，模型载入和数据复制单独进行。</p>
        {runError&&<p role="alert" className="error">{runError}</p>}
        {result?<div className="run-result" data-testid="browser-result" aria-live="polite">
          <div className="value"><small>FP32 v0</small><b>{fmt(result.baselineMs,3)} <span>ms</span></b><span>单线程 · {result.rows} × {result.cols}</span></div>
          <div className="value"><small>SIMD Q8</small><b>{fmt(result.q8Ms,3)} <span>ms</span></b><span>{result.threads} 线程 · {(result.shared?"共享内存":"普通内存")}</span></div>
          <div className="value"><small>相对 v0</small><b>{fmt(result.baselineMs/result.q8Ms)} <span>×</span></b><span>余弦相似度 {fmt(result.cosine,5)}</span></div>
        </div>:<div className="empty-result" aria-live="polite">{runState==="running"?"正在加载模型层并执行 WebAssembly。":"点「运行浏览器基准」测这台机器上的耗时。"}</div>}
      </section>
      <section className="pane" id="native">
        <div className="heading"><div><h2>CPU Roofline</h2><p>原生 C++ 实测与算术强度估算，点选一档内核查看运行值。</p></div><span className="tag">原生数据</span></div>
        {data?<><div className="native-grid">
          <div className="plot"><Roofline data={data.roofline} active={chosen}/><div className="legend"><i></i> 4 线程上界 <i></i> 1 线程上界 <em>点为各算子实测</em></div></div>
          <div className="ladder">
            <div className="filters"><label>阶段<select value={m} onChange={e=>setM(+e.target.value)}><option value={1}>Decode · M=1</option><option value={128}>Prefill · M=128</option></select></label>
            <label>线程<select value={nativeThreads} onChange={e=>setNativeThreads(+e.target.value)}><option value={1}>1 线程</option><option value={4}>4 线程</option></select></label></div>
            {gate.map(row=><button type="button" className={"bar "+(kernel===row.kernel?"selected":"")} aria-pressed={kernel===row.kernel} key={row.kernel} onClick={()=>setKernel(row.kernel)}><small>{levels[row.kernel]}</small><i><span style={{width:Math.max(3,row.speedup_vs_v0/peak*100)+"%"}}></span></i><b>{fmt(row.speedup_vs_v0,1)}×</b></button>)}
            <div className="advice"><span>{chosen?fmt(chosen.median_ms,4)+" ms · gate_proj":"已测内核"}</span><button className="secondary" onClick={explain} disabled={!chosen||adviceState==="读取中"}>解读当前运行</button></div>
            {adviceState&&<p role="status">{adviceState}</p>}
            {advice?.run_id===chosen?.run_id&&advice&&<p className="advice-response" data-testid="advice">{advice.summary} {advice.cached?"· 缓存命中":""}</p>}
          </div>
        </div><p className="caption">{data.kernels.host_cpu_model} · 上界来自 STREAM 和 FMA 实测</p></>:<p>{site.kind==="failed"?"启动本地指标服务后刷新此页。":"正在读取 Roofline 工件。"}</p>}
      </section>
      <section className="pane compact" id="kv">
        <div className="heading"><div><h2>KV Cache</h2><p>1024 Token 下的预分配池与索引。</p></div></div>
        {data&&<div className="metrics">{data.kv.runs.map(row=><div key={row.mode}><b>{row.mode.toUpperCase()}</b><strong>{fmt(row.pool_and_index_bytes/1048576)} MiB</strong><span>热路径分配 {row.decode_cpp_allocations} 次</span></div>)}</div>}
      </section>
      <section className="pane compact" id="fsm">
        <div className="heading"><div><h2>结构化解码</h2><p>同一批 30 条提示对照输出格式与工具选择。</p></div></div>
        {data&&<div className="metrics"><div><b>裸解码合规</b><strong>{data.fsm.summary.bare.schema_valid}/{data.fsm.case_count}</strong></div><div><b>FSM 合规</b><strong>{data.fsm.summary.fsm.schema_valid}/{data.fsm.case_count}</strong></div><div><b>FSM 选对工具</b><strong>{data.fsm.summary.fsm.tool_correct}/{data.fsm.case_count}</strong></div></div>}
      </section>
      {data && <Experiments datasets={data} />}
    </main>
  </div>;
}
