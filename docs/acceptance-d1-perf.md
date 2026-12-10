# D1 · SmolLM2-135M 本机性能复测

## 整模型结果

Ryzen 7 9800X3D，MSVC Release，FP16 KV。三种 EBM 使用同一 checkpoint。每组预热一次，记录三次，表中取中位数。使用参考集第一条提示词（45 tokens），从已加载的模型开始计时，首 token 包含提示词前向与 greedy 选词；后续吞吐按再生成的 64 个 token 计算。固定输入项单独测量 64 步，便于与 llama-bench 的纯 decode 工作量比较。两个实现的输入序列、量化布局与内核各有差异。

| 权重 | 线程 | 首 token（ms） | greedy 解码（tok/s） | 固定输入解码（tok/s） | llama.cpp tg64（tok/s） |
|---|---:|---:|---:|---:|---:|
| FP32 | 1 | 423.71 | 68.18 | 78.94 | — |
| Q8 | 1 | 287.86 | 97.17 | 122.09 | 191.38 |
| Q4 | 1 | 338.99 | 83.72 | 91.42 | 290.28 |
| FP32 | 4 | 401.39 | 70.90 | 78.03 | — |
| Q8 | 4 | 161.57 | 141.33 | 209.72 | 426.39 |
| Q4 | 4 | 171.77 | 141.15 | 170.77 | 693.09 |

## 内核与验证

同机旧二进制与本轮构建顺序复测。单线程、首层 MLP gate 投影，矩阵为 1536 × 576，排除打包时间。

- v2，M=128，88.2269 → 24.5281 ms，耗时比 3.60×。
- v4_q8，M=1，0.1302 → 0.0308 ms，耗时比 4.23×。
- v4_q4，M=1，0.1478 → 0.0462 ms，耗时比 3.20×。

v2 提前计算分块边界，完整 64 列和尾块分别处理。v4 的 Q8/Q4 共享逐行调度，与整模型 project 使用相同实现。AVX2 每行做一次水平归约，单输入行可按输出通道并行。此次没有采集硬件缓存计数器，不能把耗时差异单独归因于 L3。

Release 与关闭 AVX2 的构建各通过 5/5 项 CTest。优化前 verify.py --phase4 通过；优化后的源码保留在工作树，脚本在 git diff --quiet 检查处退出。JSON 记录了修改文件哈希与基础提交，旧二进制的编译版本见 microbenchmark.before。

## 复现

在仓库根目录执行 Build-Local.ps1 -BuildOnly。下面以四线程 Q4 为例，改用 fp32 或 q8 以及 1 或 4 线程即可复测全部 EBM。

```powershell
$ids = (Get-Content artifacts/hf_reference.json -Raw | ConvertFrom-Json).cases[0].prompt_token_ids
./build/eb-fsm.exe bench-generation weights/smollm2-q4.ebm 65 3 4 @ids
./build/eb-fsm.exe bench-decode weights/smollm2-q4.ebm 64 3 4
```

llama.cpp 使用 b11193 的 llama-quantize --pure，从历史对照中已校验 SHA-256 的 FP32 GGUF 生成 Q8_0 与 Q4_0。llama-bench 参数为 `-p 0 -n 64 -t 4 -ngl 0 -ctk f16 -ctv f16 -fa off -r 3 -o json`，单线程改用 `-t 1`。本次未复测 llama.cpp FP32。

[原始采样与构建信息](../artifacts/e2e_quant_bench.json)

## 提交后的补充验收

2026-12-10 在修复提交 `18f2e1a` 上复核，性能工件记录的六个关键源码文件 SHA-256 均与当前源码一致。重新执行 Release 构建、CTest（5/5）与 `verify.py --phase4` 全部退出 0。上文的工作树检查失败发生在提交前。性能表沿用同机原始采样，本次补验没有重新计时。

## 提交后重新测量

原生源码提交 18f2e1a。上述首轮数据保存在 previous_measurement，下表为提交后使用相同工作量重新测量的三次中位数。Release 和标量各通过 5/5 CTest，WASM 重新构建并实跑 Chrome 后 verify.py --phase4 退出码为 0。

| 权重 | 线程 | 首 token（ms） | greedy（tok/s） |
|---|---:|---:|---:|
| fp32 | 1 | 502.92 | 58.18 |
| q8 | 1 | 319.21 | 92.66 |
| q4 | 1 | 355.67 | 77.97 |
| fp32 | 4 | 463.79 | 61.52 |
| q8 | 4 | 178.32 | 122.56 |
| q4 | 4 | 193.22 | 121.66 |
