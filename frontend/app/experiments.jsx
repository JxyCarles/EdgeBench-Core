const num = (value, digits = 2) => Number.isFinite(value) ? value.toFixed(digits) : "—";
const rate = (count, total) => total ? `${count}/${total} · ${num(100 * count / total, 1)}%` : "—";

function median(samples) {
  if (!samples?.length) return null;
  const sorted = [...samples].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

function Panel({ id, title, data, children }) {
  return <section className="pane experiment" id={id}>
    <div className="heading"><h2>{title}</h2></div>
    {data ? children : <p className="caption">此部署暂无该实验工件。</p>}
  </section>;
}

function Table({ label, columns, children }) {
  return <div className="table-scroll" role="region" aria-label={label} tabIndex={0}>
    <table aria-label={label}>
      <thead><tr>{columns.map(column => <th scope="col" key={column}>{column}</th>)}</tr></thead>
      <tbody>{children}</tbody>
    </table>
  </div>;
}

function Quantization({ data }) {
  return <Panel id="quantization" title="30 层整模型量化对比" data={data}>
    {data && <>
      <p className="caption">{data.model} · {data.host_cpu_model} · {data.kv.toUpperCase()} KV · {data.prompt_token_ids.length} token 提示，后续解码 {data.decode_steps} token</p>
      <Table label="整模型量化实测" columns={["权重 / 线程", "TTFT (ms)", "Greedy (tok/s)", "固定输入 (tok/s)", "llama.cpp (tok/s)"]}>
        {data.runs.map(row => <tr key={`${row.precision}-${row.threads}`}>
          <th scope="row">{row.precision.toUpperCase()} / {row.threads}T</th>
          <td>{num(row.median_ttft_ms)}</td><td>{num(row.greedy_median_tps)}</td>
          <td>{num(median(row.fixed_input_decode_tps))}</td><td>{num(median(row.llama_cpp?.samples_ts))}</td>
        </tr>)}
      </Table>
      <p className="caption">TTFT 从模型已加载后开始计时。llama.cpp 为同源 GGUF 的纯解码对照。— 表示该组合无采样。</p>
    </>}
  </Panel>;
}

function FsmAblation({ data }) {
  return <Panel id="fsm-ablation" title="FSM 字段顺序消融" data={data}>
    {data && <Table label="字段顺序消融实测" columns={["实验组", "JSON 合规率", "工具正确率", "预测分布", "P50 / P95 (µs)"]}>
      {Object.entries(data.summary).map(([arm, row]) => <tr key={arm}>
        <th scope="row">{arm}</th><td>{rate(row.schema_valid, row.cases)}</td>
        <td>{rate(row.tool_correct, row.cases)}</td>
        <td><ul>{Object.entries(row.predictions).map(([name, count]) => <li key={name}>{name} {count}</li>)}</ul></td>
        <td>{num(row.mask_us.p50)} / {num(row.mask_us.p95)}</td>
      </tr>)}
    </Table>}
  </Panel>;
}

function SampleOutputs({ reuse }) {
  const names = Object.keys(reuse.questions);
  const samples = reuse.trials[0].reuse.answers;
  const outputs = Object.fromEntries(names.map((name, i) => {
    const {type, criteria} = reuse.questions[name];
    const {probabilities, winner, expected_score} = samples[i];
    if (type === "noul") return [name, {type, noul: probabilities[1]}];
    const keys = Object.keys(criteria);
    const distribution = Object.fromEntries(keys.map((key, j) => [key, probabilities[j]]));
    const common = {type, probabilities: distribution, confidence: probabilities[winner]};
    return [name, type === "choice" ? {...common, choice: keys[winner]} :
      {...common, score: expected_score, legend: Object.fromEntries(Object.entries(criteria))}];
  }));
  return <details className="experiment-sample"><summary>查看首轮复用的 noul / choice / score 实测输出</summary>
    <pre>{JSON.stringify(outputs, null, 2)}</pre>
  </details>;
}

function SystemOne({ data }) {
  const reuse = data?.prefix_reuse;
  const withReuse = reuse?.trials[0].reuse;
  return <Panel id="system-one" title="System One (Jev) 决策实验室" data={data}>
    {data && <>
      <Table label="System One 决策对照" columns={["实验组", "准确率", "ECE", "Brier", "平均每题 (ms)"]}>
        {Object.entries(data.arms).map(([name, {summary}]) => <tr key={name}>
          <th scope="row">{name}</th>
          <td><meter min={0} max={1} value={summary.accuracy} aria-label={`${name} 准确率`} />{rate(summary.correct, summary.n)}</td>
          <td>{num(summary.ece_10_bins, 3)}</td><td>{num(summary.multiclass_brier, 3)}</td>
          <td>{num(summary.mean_latency_ms, 1)}</td>
        </tr>)}
      </Table>
      <p className="caption">历史生成基线缺少候选概率。附加 Q4 组与 FP32 对照分开标识。</p>
      <h3>{withReuse.shared_prefix_tokens}-token KV 前缀复用</h3>
      <div className="metrics">
        <div><b>重复前向</b><strong>{num(reuse.median_process_wall_ms.no_reuse / 1000)} s</strong></div>
        <div><b>前缀复用</b><strong>{num(reuse.median_process_wall_ms.reuse / 1000)} s</strong></div>
        <div><b>全程加速</b><strong>{num(reuse.process_wall_speedup)}×</strong></div>
      </div>
      <p className="caption">子进程全程中位数，包含启动和权重加载。</p>
      <SampleOutputs reuse={reuse} />
    </>}
  </Panel>;
}

export default function Experiments({ datasets }) {
  return <>
    <Quantization data={datasets.e2e_quant_bench} />
    <FsmAblation data={datasets.fsm_ablation} />
    <SystemOne data={datasets.system_one_eval} />
  </>;
}
