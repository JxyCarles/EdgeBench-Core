# EdgeBench-Core Phase 3 验收

- 代码提交 d82f95e4ddc1a5f144bd90f323ac710ae494bf3c，CPU 为 AMD Ryzen 7 9800X3D 8-Core Processor，编译器为 MSVC 19.50.35728.0。
- FSM 工件采集 2026-12-09T07:18:35.827394+00:00。CPU 对照采集 2026-12-09T07:14:49.729616+00:00。运行参数和 SHA-256 见两份 JSON。
- 基准权重来自同一个固定版本的 SmolLM2 快照。F32 GGUF 由 [llama.cpp b11193](https://github.com/ggml-org/llama.cpp/releases/tag/b11193) 的转换器本机生成。官方 CPU ZIP 按 [发布页公布的 SHA-256](https://github.com/ggml-org/llama.cpp/releases/expanded_assets/b11193) 验证。

## 实际运行与退出码

| 实际运行 | 退出码 | 证据 |
| --- | ---: | --- |
| Release 编译与 CTest | 0 | [phase3-run.log](../artifacts/phase3-run.log)，5/5 |
| Phase3-Local.ps1 调用 bench_fsm_eval.py | 0 | [fsm_eval.json](../artifacts/fsm_eval.json)，30 条提示分别运行裸解码与 FSM |
| verify.py --phase3 | 0 | [phase3-run.log](../artifacts/phase3-run.log)，复核前两阶段的工件及第三阶段门槛 |
| compare_llamacpp.py | 0 | [llama_cpp_compare.json](../artifacts/llama_cpp_compare.json)，两种引擎各三轮 |
| 官方转换器 --outtype f32 | 0 | 同源 GGUF 与原始 safetensors SHA-256 已写入对照工件 |

## 本机复跑

以下使用本轮已核验的临时依赖和固定快照，在仓库根目录执行。临时目录如果已清理，先重新准备同一发布版本的工具与模型文件。

```powershell
$a = 'C:/Users/IUU/AppData/Local/Temp/edgebench-core-phase1-20261208'
$b = 'C:/Users/IUU/AppData/Local/Temp/edgebench-core-phase3'
$ckpt = "$a/hub/hub/models--HuggingFaceTB--SmolLM2-135M-Instruct/snapshots/5a33ba103645800d7b3790c4448546c1b73efc71"
./Phase3-Local.ps1 -Tokenizer $ckpt -DependencyDirectory "$a/deps"
python tools/compare_llamacpp.py --runner build/eb-fsm.exe --ebm weights/smollm2-fp32.ebm --llama-bench "$b/bin/llama-bench.exe" --gguf "$b/smollm2-fp32.gguf" --release "$b/release.json" --checkpoint $ckpt --output artifacts/llama_cpp_compare.json
```

## 结构化解码结果

| 解码模式 | 严格 JSON 可解析 | Draft 2020-12 Schema 合规 | 合规且工具选对 |
| --- | ---: | ---: | ---: |
| bare | 0/30 | 0/30 | 0/30 |
| fsm | 30/30 | 30/30 | 11/30 |

| 工具 | 该类别中选对 | 被 FSM 模式选中的总次数 |
| --- | ---: | ---: |
| get_runtime_metrics | 10/10 | 29 |
| list_recent_diagnostics | 0/10 | 0 |
| search_runbook | 1/10 | 1 |

三类只读工具各 10 条，使用同一提示、FP32 权重和 FP32 KV。两条路径都使用贪心与 256 Token 上限，在配对测试之间交替运行顺序。裸解码在 EOS 或上限停止。FSM 到达完整对象后停止，输出未经修补或重采样。工具判断以固定场景的人工标签为准，评测没有执行工具。

实际结构由 [tool_call.schema.json](../tools/tool_call.schema.json) 校验。C++ DFA 实现其一个有界子集，字段顺序固定，工具为枚举，理由用最多 72 个 ASCII 字符或短 JSON 转义。置信度只允许 0 到 1、最多三位的小数或整数。CTest 覆盖未知工具、非法置信度、缺失或超长理由、尾随文本、非法转义和多字符 Token 的状态跳转。

## 掩码耗时

启动时离线建立一次 253 状态的词表索引，用时 55.90 ms。统计 746 个真实 FSM 解码位置，单独计时整个 mask 写入区间。

| 指标 | µs/Token |
| --- | ---: |
| 平均 | 9.07 |
| P50 | 4.90 |
| P95 | 27.50 |
| 最大值 | 87.00 |

平均与 P95 均低于 500 µs。索引构建、Transformer 前向、argmax 与状态推进分别计在掩码区间外。完整提示和逐位置耗时保留在 JSON 工件。本次结果针对指定 CPU 和固定语法。

## llama.cpp 同源 CPU 对照

使用同一快照、F32 权重、FP16 KV、4 线程、无 GPU，测 128 次逐 Token 前向。各跑三轮，单位 tokens/s。两个程序均排除模型加载和预热，使用各自的微基准输入序列、线程调度、内核与内存布局。该结果描述完整单 Token 前向吞吐。官方 llama-bench b11193 的参数白名单拒绝 F32 KV，因此两边统一使用 FP16 KV。

| 引擎 | 三次样本 | 中位数 |
| --- | --- | ---: |
| EdgeBench-Core | 70.66, 71.10, 71.29 | 71.10 |
| llama.cpp | 91.56, 89.86, 85.86 | 89.86 |

## 验证边界

这是一份单一工具对象语法。任意 JSON Schema、Unicode 理由、流式 API、不受信任工具执行以及 WASM/部署属于独立工作。Schema 合规率与模型选对工具的比例应分别解读。旧版 Phase 1 和 Phase 2 工件仍可从相同仓库验证。
