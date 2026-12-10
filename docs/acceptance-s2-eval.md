# S2 · 工具路由和 KV 前缀复用实测

同源 SmolLM2-135M-Instruct，原生引擎 c3eff3e3，AMD Ryzen 7 9800X3D 8-Core Processor。沿用 Phase 3 的 30 条英文请求，每类工具 10 题。System One 对同一提示的候选 token 读取 logits。

| 组别 | 选对 | 准确率 | ECE | Brier | 平均每题引擎耗时（ms） |
|---|---:|---:|---:|---:|---:|
| bare | 0/30 | 0.0% | — | — | 5541.4 |
| json_fsm | 11/30 | 36.7% | — | — | 1714.7 |
| system_one_raw | 10/30 | 33.3% | 0.033 | 0.660 | 1254.4 |
| system_one_null_cal | 13/30 | 43.3% | 0.072 | 0.658 | 2219.1 |
| system_one_cyclic | 12/30 | 40.0% | 0.060 | 0.666 | 2860.1 |
| system_one_raw_q4 | 10/30 | 33.3% | 0.207 | 0.732 | 606.4 |

前三种 System One 组使用 FP32 权重，最后一行为额外的 Q4 raw 组。两组生成基线引用历史工件，使用 FP32 KV。System One 使用 FP16 KV 和四线程，单题耗时含真实状态与校准前向；process_wall_ms 记录含原生进程启动、权重加载和推理的全程时间。因此跨组耗时只代表各自工作负载。

ECE 使用 10 个等宽置信度区间。多类 Brier 为各类概率与独热真值的平方误差之和，再对题目取平均。历史生成基线无候选标签概率向量，两项留空。温度预先固定为 1，没有用这 30 题拟合温度。

## 按置信度保留 cyclic 预测

下表按最大候选概率分流，低于阈值的请求升级。0.34、0.35 是观察接近三分类均匀分布时的敏感性阈值；这些阈值均未作上线校准。

| 接受阈值 | 升级数 | 升级率 | 接受数 | 接受题准确率 |
|---:|---:|---:|---:|---:|
| 0.34 | 18 | 60.0% | 12 | 2/12 (16.7%) |
| 0.35 | 30 | 100.0% | 0 | — |
| 0.40 | 30 | 100.0% | 0 | — |
| 0.65 | 30 | 100.0% | 0 | — |
| 0.80 | 30 | 100.0% | 0 | — |
| 0.90 | 30 | 100.0% | 0 | — |

## 三个问题共享同一段状态

Q4 权重，同一段 308 token 的人工继电器日志，依次回答 choice、score、noul。三对配对测量，交替先运行的模式。每次通过独立原生进程执行全部三个问题，计时包含前缀和题尾。各模式题尾均为 113 次前向，前缀前向从 924 步降至 308 步。三个问题的输出分布在三次配对中最大绝对差为 0。

| 范围 | 重复前向中位数（ms） | 复用中位数（ms） | 比值 |
|---|---:|---:|---:|
| C++ 推理区间 | 16719.5 | 7067.4 | 2.37× |
| 子进程全程，含权重加载 | 16740.7 | 7087.7 | 2.36× |

## 复现与证据

在仓库根目录使用装有 tokenizers 的 Python 环境，TOKENIZER_JSON 指向同源本地 tokenizer.json；runner 应由 S1 或其后兼容源码构建。

```powershell
$env:EB_CPU_MODEL=(Get-ItemPropertyValue 'HKLM:/HARDWARE/DESCRIPTION/System/CentralProcessor/0' -Name ProcessorNameString).Trim()
python tools/bench_system_one.py --runner build/s2/eb-systemone.exe --tokenizer $env:TOKENIZER_JSON
python tools/report_system_one.py
```

这些结果衡量给定 30 条请求及所选提示。每题原始预测、分布、方法与计时保留在[实测数据](../artifacts/system_one_eval.json)。
