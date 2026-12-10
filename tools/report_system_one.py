"""Validate measured cases, calculate selective accuracy, and render the S2 acceptance report."""
import hashlib
from pathlib import Path
import json
import math
import statistics


ROOT = Path(__file__).resolve().parents[1]


def main():
    path=ROOT/"artifacts/system_one_eval.json"
    data=json.loads(path.read_text("utf-8"))
    source=json.loads((ROOT/"artifacts/fsm_eval.json").read_text("utf-8"))
    for item,filename in (("baseline_sha256","artifacts/fsm_eval.json"),
                          ("benchmark_sha256","tools/bench_system_one.py"),
                          ("encoder_sha256","backend/system_one_native.py")):
        with (ROOT/filename).open("rb") as f:
            assert hashlib.file_digest(f,"sha256").hexdigest()==data[item], filename
    tools=data["tools_in_probability_order"]
    arms=data["arms"]
    lines=["# S2 · 工具路由和 KV 前缀复用实测","",
           f"同源 SmolLM2-135M-Instruct，原生引擎 {data['git_commit'][:8]}，{data['host_cpu_model'].strip()}。沿用 Phase 3 的 30 条英文请求，每类工具 10 题。System One 对同一提示的候选 token 读取 logits。",
           "","| 组别 | 选对 | 准确率 | ECE | Brier | 平均每题引擎耗时（ms） |",
           "|---|---:|---:|---:|---:|---:|"]
    for name,arm in arms.items():
        rows=arm["cases"]
        assert len(rows)==len(source["cases"])==30
        assert [(r["id"],r["expected"]) for r in rows]==[(r["id"],r["expected_tool"]) for r in source["cases"]]
        s=arm["summary"]
        assert s["correct"]==sum(r["prediction"]==r["expected"] for r in rows)
        assert s["accuracy"]==s["correct"]/30 and math.isclose(s["mean_latency_ms"],statistics.mean(r["latency_ms"] for r in rows))
        if name.startswith("system_one"):
            assert [r["request"] for r in rows]==[c["request"] for c in source["cases"]]
            bins=[[] for _ in range(10)]
            errors=[]
            for row in rows:
                p=row["probabilities"]
                conf=max(p)
                assert len(p)==len(tools) and math.isclose(sum(p),1) and all(0<=x<=1 for x in p)
                assert row["prediction"]==tools[p.index(conf)]
                bins[min(9,int(10*conf))].append(conf-int(row["correct"]))
                errors.append(sum((x-int(tool==row["expected"]))**2 for x,tool in zip(p,tools)))
            assert math.isclose(s["ece_10_bins"],sum(abs(sum(b)) for b in bins)/30)
            assert math.isclose(s["multiclass_brier"],statistics.mean(errors))
            ece,brier=f"{s['ece_10_bins']:.3f}",f"{s['multiclass_brier']:.3f}"
        else:
            assert s["ece_10_bins"] is None and s["multiclass_brier"] is None
            ece=brier="—"
        lines.append(f"| {name} | {s['correct']}/30 | {s['accuracy']:.1%} | {ece} | {brier} | {s['mean_latency_ms']:.1f} |")
    lines+=["","前三种 System One 组使用 FP32 权重，最后一行为额外的 Q4 raw 组。两组生成基线引用历史工件，使用 FP32 KV。System One 使用 FP16 KV 和四线程，单题耗时含真实状态与校准前向；process_wall_ms 记录含原生进程启动、权重加载和推理的全程时间。因此跨组耗时只代表各自工作负载。","",
            "ECE 使用 10 个等宽置信度区间。多类 Brier 为各类概率与独热真值的平方误差之和，再对题目取平均。历史生成基线无候选标签概率向量，两项留空。温度预先固定为 1，没有用这 30 题拟合温度。","",
            "## 按置信度保留 cyclic 预测","","下表按最大候选概率分流，低于阈值的请求升级。0.34、0.35 是观察接近三分类均匀分布时的敏感性阈值；这些阈值均未作上线校准。","",
            "| 接受阈值 | 升级数 | 升级率 | 接受数 | 接受题准确率 |","|---:|---:|---:|---:|---:|"]
    policy=[]
    for threshold in (.34,.35,.40,.65,.80,.90):
        keep=[r for r in arms["system_one_cyclic"]["cases"] if max(r["probabilities"])>=threshold]
        correct=sum(r["correct"] for r in keep)
        acc=correct/len(keep) if keep else None
        policy.append(dict(accept_if_max_probability_at_least=threshold,escalated=30-len(keep),
                           escalated_fraction=(30-len(keep))/30,accepted=len(keep),accepted_correct=correct,
                           retained_accuracy=acc))
        score=f"{correct}/{len(keep)} ({acc:.1%})" if keep else "—"
        lines.append(f"| {threshold:.2f} | {30-len(keep)} | {(30-len(keep))/30:.1%} | {len(keep)} | {score} |")
    data["cyclic_selective_accuracy"]=policy
    kv=data["prefix_reuse"]
    pairs=kv["trials"]
    wall={k:statistics.median(pair[k]["process_wall_ms"] for pair in pairs) for k in ("no_reuse","reuse")}
    kv["median_process_wall_ms"]=wall
    kv["process_wall_speedup"]=wall["no_reuse"]/wall["reuse"]
    on,off=pairs[0]["reuse"],pairs[0]["no_reuse"]
    lines+=["","## 三个问题共享同一段状态","",
            f"Q4 权重，同一段 {on['shared_prefix_tokens']} token 的人工继电器日志，依次回答 choice、score、noul。三对配对测量，交替先运行的模式。每次通过独立原生进程执行全部三个问题，计时包含前缀和题尾。各模式题尾均为 {on['question_tokens']} 次前向，前缀前向从 {off['prefix_steps']} 步降至 {on['prefix_steps']} 步。三个问题的输出分布在三次配对中最大绝对差为 {max(p['max_probability_delta'] for p in pairs):.3g}。",
            "","| 范围 | 重复前向中位数（ms） | 复用中位数（ms） | 比值 |","|---|---:|---:|---:|",
            f"| C++ 推理区间 | {kv['median_no_reuse_ms']:.1f} | {kv['median_reuse_ms']:.1f} | {kv['speedup']:.2f}× |",
            f"| 子进程全程，含权重加载 | {wall['no_reuse']:.1f} | {wall['reuse']:.1f} | {kv['process_wall_speedup']:.2f}× |",
            "","## 复现与证据","","在仓库根目录使用装有 tokenizers 的 Python 环境，TOKENIZER_JSON 指向同源本地 tokenizer.json；runner 应由 S1 或其后兼容源码构建。","","\x60\x60\x60powershell",
            "$env:EB_CPU_MODEL=(Get-ItemPropertyValue 'HKLM:/HARDWARE/DESCRIPTION/System/CentralProcessor/0' -Name ProcessorNameString).Trim()",
            "python tools/bench_system_one.py --runner build/s2/eb-systemone.exe --tokenizer $env:TOKENIZER_JSON",
            "python tools/report_system_one.py","\x60\x60\x60","",
            "这些结果衡量给定 30 条请求及所选提示。每题原始预测、分布、方法与计时保留在[实测数据](../artifacts/system_one_eval.json)。"]
    artifact=path.with_suffix(".tmp")
    artifact.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    artifact.replace(path)
    (ROOT/"docs/acceptance-s2-eval.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("\n".join(lines[:13]))

if __name__=="__main__":
    main()

