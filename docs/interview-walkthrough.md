# EdgeBench-Core 面试复盘

## Phase 1 先看一条完整证据链

固定模型版本 → Python 导出权重及 PyTorch 参考 → C++ 映射权重 → 用相同矩阵比较内核 → 对照误差与性能 → 读原始 JSON。先看 [Phase 1 验收](acceptance-phase1.md)，再沿下列函数走一遍。

| 问题 | 读哪里 | 要说清的权衡 |
| --- | --- | --- |
| 为什么自定义权重格式？ | [export_weights.py](../tools/export_weights.py) 的 write_ebm 和 [loader.cpp](../engine/src/loader.cpp) 的 ModelFile | 文件头和目录定义边界，载荷 64 字节对齐。把磁盘文件映射为只读视图。基准准备阶段会把 FP32 权重转成内核布局，把量化块读入工作缓冲，因此整个实验不等于没有数据复制。 |
| 五个版本为什么表现不同？ | [engine/kernels](../engine/kernels) 下 v0 到 v4 的入口 | v0 以 i-j-k 作基线，v1 改成 i-k-j 让 B 和 C 的行访问连续，v2 增加分块和预取，v3 用 4×16 寄存器分块，v4 在点积内部拆量化块。逐档优化不保证逐档变快。 |
| CPU 不支持 AVX2 怎么办？ | [gemm_v3_avx2.cpp](../engine/kernels/gemm_v3_avx2.cpp) 的 avx2，以及 [avx2_math.cpp](../engine/kernels/avx2_math.cpp) | 常规翻译单元留在基线 ISA。CPUID 检查 AVX2/FMA，XGETBV 检查系统保存 YMM 状态。分派失败时 FP32 跑 v2，量化点积跑标量解码。 |
| Q4 怎么省内存？ | [gemm_v4_quant_fused.cpp](../engine/kernels/gemm_v4_quant_fused.cpp) 的 pack 和 v4，以及 avx2_math.cpp 的 row_dot_q4_avx2 | 一个组 32 个权重，用 16 字节表示 nibble，加 4 字节 scale。直接拆位并算点积，省下整张反量化权重缓冲。拆包和 SIMD 转换仍消耗时间。 |
| Roofline 怎么测？ | [roofline.cpp](../benchmarks/roofline.cpp) 的 bandwidth、median 和 main，另看 avx2_math.cpp 的 avx_fma_peak | STREAM 与独立 FMA 链分别测持续带宽、计算吞吐。点的横轴是理论最少张量字节所出的算术强度。它可以提出瓶颈假设，定位某个内核的真实访存还要进一步采集证据。 |
| 正确性怎样复查？ | [test_kernels.cpp](../engine/tests/test_kernels.cpp) 的 fp_checks 与 main，以及 [verify.py](../verify.py) | FP32 看最大绝对偏差，INT8/INT4 看余弦相似度。测试同时核对 Python 导出量化块与 C++ 重打包、残缺组及坏文件头。PyTorch Token 参考用于后续完整前向。 |

建议复述一个反例。先从验收表找出同一矩阵上 Q4 的文件大小优势，然后指出 M=1 时优化过的 FP32 v1 仍更快。把体积、矩阵级延迟和完整模型 Token 吞吐分开，后者需要 Phase 2 的完整前向才能验证。

## Phase 2 从 token ID 到下一个 token

| 问题 | 对应实现 | 可复述的取舍 |
| --- | --- | --- |
| 完整前向从哪里开始？ | [model.cpp](../engine/src/model.cpp) 的 Model::step 与 [ops.cpp](../engine/src/ops.cpp) | token 查嵌入，每层做 RMSNorm、Q/K/V 投影、RoPE、GQA、残差与 SwiGLU，最后用词表投影取下一 token。只在需要出 logits 的位置执行词表投影。 |
| 为什么 9 个 Q 头只存 3 个 KV 头？ | Model::step 中 h/group 的索引 | 每组 query 共享一份 K/V。因果范围由已追加的 token 限定，历史 K 不重复做 RoPE。 |
| 页池实际如何走地址？ | [kv_cache.cpp](../engine/src/kv_cache.cpp) 的 append、record、reset | 每页 16 个 token，逻辑层与页号映射到物理池，页内直接算偏移。页表与缓存先分配。reset 重置长度和页水位，旧数据不再可见。 |
| INT8 缓存在哪丢精度？ | KvCache::write、value_at 和 attend | 每 token 每头分别给 K、V 算对称 scale。K 的量化影响打分，V 的量化影响累积输出。节省背后有 scale 和解码成本。 |
| 怎样区分第一次误差与生成放大？ | [main.cpp](../engine/src/main.cpp) 的 compare_cache 与 [check_forward.py](../tools/check_forward.py) | 一次测试两边各自续写，一次每步给相同历史。在同一历史下看 Top-1 差异和 logits，定位量化第一次改变选择的地方。 |

源数据和数值口径见 [Phase 2 验收](acceptance-phase2.md)。

## Phase 3 从任意 logits 到合法工具对象

| 问题 | 对应实现 | 可复述的取舍 |
| --- | --- | --- |
| 一个 Token 横跨两三个 JSON 字符怎么办？ | [fsm_decoder.cpp](../engine/src/fsm_decoder.cpp) 的 ToolGrammar::advance 与 TokenMask 构造 | 用全部 Token 字节推进 DFA。完整 Token 在该状态的每个字节都要合法。 |
| 为什么单步快？ | TokenMask::apply_logit_mask 与 [fsm_main.cpp](../engine/src/fsm_main.cpp) | 词表到状态的转换预先完成。热路径复用缓冲，把非法 logits 写成负无穷，合法值沿用模型原值。冷启动和逐 Token 成本分别计时。 |
| 怎么保证能及时结束？ | ToolGrammar 的理由计数与置信度分支 | 理由和小数有界，完成 JSON 就进入终态。非法字节和 EOS 不参加采样。 |
| 为什么 100% 合规仍可能选错？ | [bench_fsm_eval.py](../tools/bench_fsm_eval.py) 的 schema_decode 与逐例评分 | Schema 检查字段和取值域，工具是否符合场景要与标签比较。 |
| 横向比较控制了什么？ | [compare_llamacpp.py](../tools/compare_llamacpp.py) 与 [对照工件](../artifacts/llama_cpp_compare.json) | 用同源 F32、FP16 KV 与同线程/长度。每个引擎保留自己真实的执行机制，说明可比口径与仍存在的差异。 |

详见 [Phase 3 验收](acceptance-phase3.md)。

## Phase 4 浏览器如何真实运行 C++ 内核

| 问题 | 对应实现 | 可复述的取舍 |
| --- | --- | --- |
| 网页为什么能测真实矩阵？ | [wasm_bindings.cpp](../wasm/wasm_bindings.cpp) 的 eb_scalar、eb_simd_q8 | C++ 与 Emscripten 产物负责计算。朴素分支复用 v0，SIMD 分支逐量化组拆包，在向量寄存器内乘加。 |
| 四线程怎么形成？ | wasm_bindings.cpp 的 q8_rows 与 [bench-worker.mjs](../frontend/public/bench-worker.mjs) | 独立 Worker 负责调度，内部 pthread 按行分块并 join，工作不阻塞页面主线程。 |
| 怎样证明跑的是同一份数据？ | [export_web_asset.py](../tools/export_web_asset.py)、bench-worker.mjs 与 [verify-browser.mjs](../frontend/scripts/verify-browser.mjs) | 导出前校验 EBM，浏览器核对单层权重摘要。同一输入分别经过 v0 和 Q8，用余弦对齐和原始样本复核结果。 |
| 为什么轻量 API 只占几十 MiB？ | [storage.py](../backend/storage.py)、[advisor.py](../backend/advisor.py) 和 [Dockerfile](../Dockerfile) | API 主要读 SQLite 中的指标与缓存。大权重和 SDK 在离线构建端，浏览器单独获取所需模型层。 |
| 哪些时延可以比较？ | [Phase 4 验收](acceptance-phase4.md) | 页面实跑和原生 CPU Roofline 是独立实验。只有同一次、同形状、同浏览器设置的调用数据适合直接作比。 |

## 整模型量化复测

四线程 greedy 解码中，Q8 和 Q4 分别达到 141.33 和 141.15 tok/s。解释这些数据时，应指出工作量、线程数和 KV 精度。首 token 延迟与后续吞吐分开计时。详见 [D1 性能复测](acceptance-d1-perf.md)。

### D1 热路径与测量边界

v4 将跨编译单元的调用从每个 32 权重块一次降到每行一次。Q4、Q8 分别实例化，scale 乘加保留在 SIMD 寄存器中，行尾统一水平归约。M=1 时按输出通道分配线程，project 与单矩阵基准共享这套实现。v2 将分块边界移出内层，完整 64 列使用固定循环长度，尾块单独处理。

四线程固定输入下 Q8 为 209.72 tok/s，Q4 为 170.77 tok/s。查看 avx2_math.cpp 可见两者都将量化权重转成浮点与激活相乘，Q4 另需拆半字节并调整偏移。同源 llama.cpp Q4_0 为 693.09 tok/s；目前没有硬件计数器或该次运行的热点采样，不能据此判定具体指令、L3 命中或单一瓶颈。固定输入与 greedy 的上下文长度、选词工作也不同。

## D2：格式约束与工具选择

- bare：符合约束 0/30，工具正确 0/30。
- fsm_tool_first：符合约束 30/30，工具正确 12/30。
- fsm_reason_first：符合约束 30/30，工具正确 10/30。
- fsm_reason_first_1shot：符合约束 30/30，工具正确 10/30。

ToolGrammar 按字段顺序连接同一套状态，TokenMask 限定每步可选 token。改变顺序后 5 题改对、7 题改错。单示例还引入了示例工具的偏好。[逐组分析与复现方法](acceptance-d2-fsm.md)

## System One 的研究结果与服务边界

30 条平衡工具路由题，FP32 raw、空上下文校准、循环换位依次选对 10、13、12 题。Q4 raw 在 30 题上均选择同一工具。308-token 的同一段状态上回答三问，前缀复用把重复前向 924 步降为 308 步，含进程启动的三次中位数由 16.74 秒降为 7.09 秒，输出分布相同。这组结果分别回答语义质量和计算复用两个问题。[S2 原始评测与口径](acceptance-s2-eval.md)

POST /v1/systemone 对共享 state 的多个问题做本机前向。noul 返回 Yes 概率；choice 返回选项与分布；score 返回档位期望与分布。上游耗时、HTTP 全程和下游超时属于不同计时区间。[S3 本地接口与验证](acceptance-system-one.md)
