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
