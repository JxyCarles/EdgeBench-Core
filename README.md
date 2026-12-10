# EdgeBench-Core

C++20 CPU 推理内核实验。Phase 1 从固定提交的 SmolLM2-135M-Instruct 导出权重，对该模型的矩阵做数值比对、核性能对照和 Roofline 估算。

`tools/export_weights.py` 使用 PyTorch、Transformers 与 NumPy，运行在导出端。它写 FP32、Q8 与 Q4 文件，以及 3 个固定提示各 32 个 PyTorch 贪心 Token。C++ 内核独立于 Python。

在项目根目录运行以下命令。先准备导出环境，然后执行编译、测试、跑分和验收。

```powershell
$env:EB_CPU_MODEL = (Get-ItemPropertyValue 'HKLM:/HARDWARE/DESCRIPTION/System/CentralProcessor/0' -Name ProcessorNameString).Trim()
./Export-Local.ps1
./Build-Local.ps1
```

量化格式是项目自己的 EBM1。组长固定 32，用 FP32 scale。Q8 数据每组 36 字节，Q4 每组 20 字节。Q4 把组内前 16 个值放低四位，后 16 个放高四位，解码减去偏置 8。不可用 GGUF 加载器读取。所有多字节字段小端，数据起点按 64 字节对齐。文件头中的 SHA-256 覆盖从第 256 字节到文件结束，`verify.py` 会重新核验。

构建脚本使用 MSVC、CMake 和 Ninja。只有 SIMD 翻译单元启用 AVX2，运行时由 CPUID 与 XGETBV 选择路径。单线程和 4 线程都测。Roofline 的算术强度以理论最少张量字节数估算。后续阶段再处理完整 C++ 前向、KV Cache、受限解码与浏览器集成。

导出端本轮验证包版本为 Python 3.13.9、PyTorch 2.15.0+cpu 与 Transformers 4.57.6。可用 `python -m pip install --target .deps transformers==4.57.6` 创建独立的转换依赖，并通过 `Export-Local.ps1 -TorchSitePackages <site-packages>` 引用机器上已有的 CPU PyTorch。

## Phase 2 本地运行

在 PowerShell 运行 `./Phase2-Local.ps1`，会重新构建、运行 CTest 和产出 `artifacts/kv_bench.json`、`artifacts/forward_validation.json`。Phase 1 的基准工件保留。只复核现有工件时运行 `python verify.py --phase2`。

C++ CLI 接受模型文件、KV 模式、输出长度和 prompt token ID。例如：

```powershell
./build/eb-run.exe run weights/smollm2-fp32.ebm fp32 4 1 9690 198
```

第三个参数可换 `fp16` 或 `int8`。这里的精度选项用于 KV。权重本身由选定的 EBM 文件决定。完整验收见 [Phase 2 验收](docs/acceptance-phase2.md)。

## Phase 3 结构化工具选择

在 PowerShell 运行 Phase3-Local.ps1，提供已下载的 SmolLM2 tokenizer 目录与可选的隔离 Python 依赖目录。评测需要 Transformers 和 jsonschema。入口源码和可复跑命令说明见 [Phase 3 验收](docs/acceptance-phase3.md)。两引擎对照脚本可通过 python tools/compare_llamacpp.py --help 查看参数。它使用已从同一模型快照转换出的 F32 GGUF。

## Phase 4 本地控制台

浏览器入口为 [127.0.0.1:3777](http://127.0.0.1:3777/)，指标 API 为 [127.0.0.1:8877](http://127.0.0.1:8877/healthz)。编译、控制台启动和回归方法见 [Phase 4 验收](docs/acceptance-phase4.md)。
