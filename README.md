# EdgeBench-Core

从零实现的 **C++20 端侧 Transformer 推理引擎与性能评测实验室**（基于 `SmolLM2-135M-Instruct`），涵盖渐进式矩阵算子优化、块池化量化 KV Cache、FSM 受限 JSON 解码、Jev 范式 `System One` 快决策引擎以及 Emscripten WASM 浏览器多线程实跑看板。

---

## 核心特性

- **5 阶段渐进 GEMM/GEMV 与 `EBM1` 量化内核**：实现 `v0`（朴素）→ `v1`（循环重排+OpenMP）→ `v2`（分块向量化）→ `v3`（AVX2+FMA 微内核，含 CPUID 运行时回退）→ `v4`（Q8_0 / Q4_0 融合反量化整行归约）；支持自定义 64 字节对齐 `EBM1` 二进制格式与内存映射加载。
- **块池化量化 KV Cache**：支持 `FP32` / `FP16` / `INT8`（per-token per-head 对称量化），Decode 期零动态堆分配；支持 `KvCache::truncate()` 与 `Model::rewind()` 零拷贝前缀回滚。
- **FSM 受限结构化解码**：预构建词表状态转移索引 `TokenMask`，在线微秒级屏蔽非法 Token 保障 100% Schema 合规，并内置 `tool_first` vs `reason_first` 字段顺序消融评测。
- **Jev 范式 `System One` 快决策引擎（`POST /v1/systemone`）**：单次前向计算直接输出校准后的 `noul`（Yes/No）、`choice`（多选路由）与 `score`（分档评分），支持 `raw` / `null_cal` / `cyclic` 去偏校准与多问题 KV 前缀复用。
- **Emscripten WASM + Next.js 控制台**：开启 COOP/COEP 响应头，在浏览器内直接调度 1/4 线程 WASM SIMD 算子与本地量化性能图表联动。

---

## 实测验证概览

| 模块 / 指标 | 实测结果 | 参考记录 |
| :--- | :--- | :--- |
| 原生与标量回退 CTest | Release（AVX2）**6/6** 通过；禁用 AVX2 标量回退 **6/6** 通过 | [V1.0 终局验收](docs/acceptance-v1-final.md) |
| 30 层整模型端到端（4 线程） | FP32 `61.52 tok/s`、Q8 `122.56 tok/s`（固定输入 `209.72 tok/s`）、Q4 `121.66 tok/s` | [D1 性能复测](docs/acceptance-d1-perf.md) |
| FSM 结构化解码 | JSON 合规率 **30/30**（裸生成 `0/30`）；掩码中位延迟 **4.60–4.90 µs** | [D2 消融验收](docs/acceptance-d2-fsm.md) · [Phase 3](docs/acceptance-phase3.md) |
| System One KV 前缀复用 | 308-token 共享日志连续回答 3 题，C++ 推理 **2.37×**、端到端进程 **2.36×** 提速 | [S2 实测报告](docs/acceptance-s2-eval.md) |
| 浏览器 WASM SIMD（Chrome） | 4 线程 Q8 相对单线程 v0 加速 **18.39×**（`0.0460 ms` vs `0.8460 ms`，余弦 `0.9999844`） | [Phase 4 验收](docs/acceptance-phase4.md) |
| 容器运行态资源 | 非 root `10001:10001`、只读根文件系统、`cap_drop=ALL`，采样 **38.23 MiB / 256 MiB** | [V1.0 终局验收](docs/acceptance-v1-final.md) |

---

## 快速开始

### 1. 导出权重与构建 C++ 引擎（Windows PowerShell）

```powershell
$env:EB_CPU_MODEL = (Get-ItemPropertyValue 'HKLM:/HARDWARE/DESCRIPTION/System/CentralProcessor/0' -Name ProcessorNameString).Trim()
./Export-Local.ps1
./Build-Local.ps1
```

### 2. 运行前向推理与验收检查

```powershell
./build/eb-run.exe run weights/smollm2-fp32.ebm int8 4 1 9690 198
python verify.py --phase4
```

### 3. 启动本地控制台与 API

```powershell
./Start-Phase4.ps1 -Service api
./Start-Phase4.ps1 -Service web
```

默认本地访问地址：前端控制台 `http://127.0.0.1:3777/`，指标与 `/v1/systemone` API `http://127.0.0.1:8877/healthz`。

---

## 核心目录结构

- `engine/include/eb/` & `engine/src/`：张量视图、内存映射加载器、量化 KV Cache、Transformer 前向、FSM 掩码与 `System One` 内核
- `engine/kernels/`：`v0`~`v4` GEMM/GEMV 与 AVX2/FMA 算子实现
- `benchmarks/`：STREAM Triad 内存带宽与 FMA 算力峰值 Roofline 基准
- `wasm/`、`backend/`、`frontend/`：Emscripten WASM 绑定、FastAPI + SQLite WAL 轻量后端与 Next.js 控制台
- `tools/`、`artifacts/`、`docs/`：权重导出脚本、消融评测脚本、实测 JSON 工件与分阶段验收文档
