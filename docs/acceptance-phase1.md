# EdgeBench-Core Phase 1 验收

源码提交 a25edfbc65ab3920c5c1e385c33d82aba774b2ce。首轮采集 2026-12-08T04:35:31.3716264+00:00，复跑 2026-12-08T04:36:23.6241166+00:00。CPU 为 AMD Ryzen 7 9800X3D 8-Core Processor，编译器为 MSVC 19.50.35728.0。构建参数保存在两轮 JSON。导出环境为 Python 3.13.9, torch 2.15.0+cpu, transformers 4.57.6。

## 实际运行

| 操作 | 命令入口 | 退出码 | 证据 |
| --- | --- | --- | --- |
| 固定版本的模型离线导出 | Export-Local.ps1 -LocalOnly | 0 | [export.log](../artifacts/export.log) · [hf_reference.json](../artifacts/hf_reference.json) |
| Release 编译、CTest、首轮跑分和产物校验 | Build-Local.ps1 | 0 | [phase1-run.log](../artifacts/phase1-run.log) |
| 用同一可执行文件和权重复跑 | build/eb-bench.exe weights artifacts/repeat UTC CPU_MODEL | 0 | [repeat.log](../artifacts/repeat.log) · [repeat/kernels.json](../artifacts/repeat/kernels.json) |
| 禁用 AVX2 重编与 CTest | cmake -DEB_AVX2=OFF，ctest --test-dir build/scalar -C Release | 0 | [scalar-fallback.log](../artifacts/scalar-fallback.log) |

复现时先按 README 准备转换依赖。此机器的导出用 Conda daily 解释器和原 EdgeBenchStudio 已装的 CPU PyTorch，通过 Export-Local.ps1 的参数读取隔离依赖及模型缓存。模型和依赖下载到临时目录，导出本身设置离线。

构建中曾遇到 MSVC OpenMP 在计时 lambda 里无法读取捕获参数的 C2326。将线程数在进入计时循环前设定后重编，当前提交与三份工件的源码版本一致。

## 权重与正确性

模型为 HuggingFaceTB/SmolLM2-135M-Instruct，发布提交 5a33ba103645800d7b3790c4448546c1b73efc71，导出 272 个张量并保留共享词嵌入的配置。三条固定提示各生成 32 个 PyTorch 贪心 Token，记录首层和末层激活统计。

| 精度 | 文件大小 MiB | EBM 载荷 SHA-256 |
| --- | ---: | --- |
| FP32 | 513.17 | `1d6a7bd25d0cbd3e3816c8e6233d2f2f632afe420c51accaa9ef27eeff9faccb` |
| Q8 | 144.45 | `093715a47880d0d35d949bddeff2baabbb49686cb8fbd248176ccc859292c1ca` |
| Q4 | 80.32 | `f7493d18326e19052e7fc9ac34125495103edf93715cd0729c4d21ce311fa468` |

- CTest 使用三张真实权重矩阵，覆盖 M=1、7、128，另测 5×19×13 的尾块，以及坏文件头、残缺量化组的拒绝路径。
- 首轮基准中，v1–v3 对 v0 的最大绝对误差为 **9.537e-06**，门槛为小于 0.0001。Q8 与 Q4 的最低余弦相似度分别为 **0.99997709** 与 **0.99135171**，门槛为大于 0.995 与 0.975。
- SIMD 构建打印 avx2_dispatch=1，禁用 AVX2 的构建打印 avx2_dispatch=0。两套 CTest 均通过。后者覆盖标量路径，没有使用另一台无 AVX2 的机器。
- verify.py 复核权重哈希、工件元数据、数值指标和 72 条记录的数量。硬编码的只有测试门槛、矩阵清单与输入随机种子，耗时、带宽和精度全部由程序计算。

## 本机 CPU 数据

下表为同一真实矩阵 layer 0 gate_proj 的单线程结果，N=1536、K=576。每组预热 2 次、计时 7 次取中位数，计时区间外完成转置、打包准备以及 mmap。线程数是 OpenMP 配置值，部分小矩阵路径实际采用串行。两轮记录分别保留，时延会随机器负载波动。完整结果见 [kernels.json](../artifacts/kernels.json)。

| M | 内核 | 首轮中位数 ms | 复跑中位数 ms | 首轮相对 v0 |
| ---: | --- | ---: | ---: | ---: |
| 1 | v0 | 0.80270 | 0.84090 | 1.00× |
| 1 | v1 | 0.04700 | 0.06270 | 17.08× |
| 1 | v2 | 0.70990 | 0.74070 | 1.13× |
| 1 | v3 | 0.08080 | 0.08260 | 9.93× |
| 1 | v4_q8 | 0.11830 | 0.12590 | 6.79× |
| 1 | v4_q4 | 0.25380 | 0.15810 | 3.16× |
| 128 | v0 | 104.70490 | 104.96560 | 1.00× |
| 128 | v1 | 6.48400 | 6.51610 | 16.15× |
| 128 | v2 | 92.28560 | 92.38520 | 1.13× |
| 128 | v3 | 3.30270 | 3.15240 | 31.70× |
| 128 | v4_q8 | 16.96940 | 16.12410 | 6.17× |
| 128 | v4_q4 | 20.37700 | 18.76210 | 5.14× |

首轮的 v1 在这张矩阵的 Decode 尺寸 M=1 上快于 Q4。Q4 的文件体积收益由实测导出证明，解码速度根据各矩阵和内核单独判断。当前 v2 在这张矩阵上也慢于 v1，分块和预取的效果取决于实现和数据尺寸。具体根因还需要硬件计数器支撑。

## Roofline

| 线程 | STREAM 有效带宽 GB/s | AVX2 FMA GFLOP/s |
| ---: | ---: | ---: |
| 1 | 33.07 | 144.45 |
| 4 | 38.47 | 553.63 |

STREAM 使用三个各 128 MiB 数组，10 轮取中位数。浮点上限测试使用 8 条独立 FMA 链，5 轮取中位数。算子横坐标使用最少张量字节估算，纵坐标使用等效 FP32 运算量除以实测时间。该估算不计缓存重复搬运、写分配和量化拆包额外运算。两轮原始点分别记录在 [roofline.json](../artifacts/roofline.json) 与 [repeat/roofline.json](../artifacts/repeat/roofline.json)。

## 验证边界

本阶段的 C++ 对齐对象是矩阵运算。完整 C++ Transformer 前向、与 PyTorch 的逐 Token 对齐、KV Cache、FSM、WASM 和部署属于后续阶段。Windows x64 已实跑，POSIX 映射分支仍需在对应平台验证。没有进行云端部署。
