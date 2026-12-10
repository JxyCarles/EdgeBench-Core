# EdgeBench-Core Phase 2 验收

- 本次源码提交 bcac814b4efb56f55f2fb2f95ffb979ea9eb5c18，PyTorch 参考保留自 Phase 1 提交 a25edfbc65ab3920c5c1e385c33d82aba774b2ce。
- AMD Ryzen 7 9800X3D 8-Core Processor，MSVC 19.50.35728.0。KV 基准采集于 2026-12-08T05:11:02.5547598+00:00，文本对照采集于 2026-12-08T05:11:02.738218+00:00。实际编译参数记录在 JSON 工件。
- 模型从 [SmolLM2 固定版本配置](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/blob/5a33ba103645800d7b3790c4448546c1b73efc71/config.json) 导出。以 [同版本 Transformers Llama 实现](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/llama/modeling_llama.py) 核对 RoPE 的半区旋转及 GQA 配置。

## 实际运行与退出码

| 实际运行 | 退出码 | 检查范围 |
| --- | ---: | --- |
| PowerShell 执行 ./Phase2-Local.ps1 | 0 | Release 编译，CTest 4/4，文件关联及阶段工件复核 |
| 脚本内运行 test-kv-cache.exe，使用 SmolLM2 FP32 EBM 参数 | 0 | 三种缓存精度，1024 token，页表与池字节数，热路径分配及抽样误差 |
| 脚本内运行 tools/check_forward.py --with-quantized-kv | 0 | 三条提示，三种 KV 模式，另外比较同前缀 Top-1 |
| 运行 verify.py --phase2 | 0 | 校验 Phase 1 原始权重 SHA-256 与两代工件，Phase 2 工件提交号、token 和内存门槛 |
| 运行 eb-run.exe 并改用 Q8 与 Q4 EBM | 0 | 每个量化权重版本用真实提示生成 8 个 token，确认加载、嵌入查表和词表投影贯通 |

初次构建修复了量化 embedding 字节步长的 MSVC 类型推导报错。随后修复了增量构建中 Ninja 未捕获生成头文件依赖、导致工件带旧 Git SHA 的问题。最终增加显式依赖并完整重跑，Phase 1 原始工件未覆盖。原始运行记录见 [phase2-run.log](../artifacts/phase2-run.log)。

## 完整前向

| 提示样本 | FP32 KV 自由生成 | FP16 KV 自由生成 | INT8 KV 自由生成 | INT8 KV 同前缀 Top-1 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 32/32 | 32/32 | 32/32 | 32/32 |
| 2 | 32/32 | 32/32 | 32/32 | 32/32 |
| 3 | 32/32 | 32/32 | 4/32 | 31/32 |

三种 KV 对照都使用同一份 FP32 权重。自由生成每次把自己的选择喂回模型，固定前缀实验让各模式每次收到相同的 PyTorch 参考 token。FP32 与参考逐位置相比为 **96/96**。FP16 自由生成 96/96，同前缀 96/96。INT8 自由生成 **68/96**，同前缀 **95/96**。这些是三条固定提示的样本结果。

- 样本 3 首次固定前缀分歧在第 4 个位置。FP32 对 INT8 选中词的 logit 优势为 0.185436。

数据见 [forward_validation.json](../artifacts/forward_validation.json)。额外的 Q8/Q4 权重加载验证见 [quant_weight_smoke.json](../artifacts/quant_weight_smoke.json)。这些短样本未对量化权重设相同输出门槛。

## KV Cache 实测

使用模型的 30 层、3 个 KV 头、每头 64 维和 16 token 一页。每种模式填满 1024 token。下表内存为池、页表和各层长度数组的保留容量，已包含 INT8 的 scale。计算和打分临时缓冲提前分配。

| KV 精度 | 池和索引 MiB | decode C++ 分配次数 | 最后一个 token 全层追加 µs | 单头注意力平均 µs | 抽样输出最大误差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 45.015 | 0 | 6.00 | 125.49 | 0 |
| FP16 | 22.515 | 0 | 17.90 | 172.74 | 8.6119e-06 |
| INT8 | 11.968 | 0 | 29.70 | 155.20 | 0.00017777 |

INT8 同口径比 FP32 省 **73.41%**，比 FP16 省 **46.84%**，均达到指令书门槛。分配计数测试在追加和注意力的有效输入路径上插桩全局 C++ new，包括对齐分配。热路径源码使用预分配缓冲并且没有直接调用 malloc 或扩容。此计数范围为 KV 热路径，未统计模型启动和 OpenMP 运行时。

注意力延迟是固定种子输入、最后一层单头操作的平均值，尾部追加是所有层的一次更新。抽样误差来自该循环最终查询。单算子延迟与完整生成用时分开保存。详见 [kv_bench.json](../artifacts/kv_bench.json)。

## 验证边界

Windows x64 已验收。完整前向实现当前验证的是固定版本 SmolLM2 的 Llama 路径，命令行以整型 token ID 输入输出，单位请求顺序 prefill 与 decode。KV 预分配池服务于单序列，测量口径不包含并发调度、进程 RSS、困惑度或长文本任务质量。FSM、横向对照、WASM 与部署属于后续阶段。
