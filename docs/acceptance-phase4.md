# EdgeBench-Core Phase 4 本地验收

运行入口 [浏览器控制台](http://127.0.0.1:3777/)，指标 API [8877/healthz](http://127.0.0.1:8877/healthz)。WASM 构建提交 3a184c7509cd985b07dffd42cc00d6dcfef91fd6。源权重的摘要、版本、编译参数及文件 SHA-256 记录在 [WASM 清单](../frontend/public/wasm/manifest.json)。

## 实际运行

| 验收动作 | 退出码 | 证据 |
| --- | ---: | --- |
| Emscripten 编译并导出真实权重层 | 0 | [phase4-wasm-build.log](../artifacts/phase4-wasm-build.log) |
| Next.js Release 构建 | 0 | [phase4-next-build.log](../artifacts/phase4-next-build.log) |
| Chrome 浏览器 1/4 线程、交互和响应式复核 | 0 | [wasm_browser.json](../artifacts/wasm_browser.json) · [页面截图](../artifacts/phase4-ui.png) |
| 原生回归 CTest | 0 | [phase4-native.log](../artifacts/phase4-native.log)，5/5 |
| verify.py --phase4 | 0 | [phase4-verify.log](../artifacts/phase4-verify.log)，四阶段工件校验 |
| Docker Desktop 本地容器构建、权限与内存 | 0 | [构建日志](../artifacts/phase4-container-build.log) · [采样证据](../artifacts/phase4_container.json) |

## 浏览器实跑

Chrome 158.0.8127.108 实测。主页面返回 COOP same-origin 和 COEP require-corp，主页面及 Worker 均满足 crossOriginIsolated，WASM Heap 使用 SharedArrayBuffer。模块反汇编确认有共享内存及 f32x4.mul SIMD 指令。相关机制可查 [Emscripten pthread 文档](https://emscripten.org/docs/porting/pthreads.html)。

本次读取 SmolLM2 的 model.layers.0.mlp.gate_proj.weight，形状为 1536×576。FP32 从 Phase 1 导出的模型权重转为 v0 访存布局，Q8 沿用每 32 个权重的原打包记录。输入激活是可重复的固定种子向量。Worker 执行真实算子，Web 页面不加载完整 Transformer。

每种内核预热 2 次，11 组采样，每组 5 次，取每次调用耗时的中位数。下表分母始终为单线程 v0。Q8 内核在 4 线程模式报告实际创建并参与运行的总线程数，计时包含调度和 join。模型载入、权重摘要校验和数据复制在计时区间外。

| Q8 线程 | v0 FP32 中位数 ms | SIMD Q8 中位数 ms | 相对 v0 | 余弦相似度 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.8550 | 0.0880 | 9.72× | 0.9999844 |
| 4 | 0.8460 | 0.0460 | 18.39× | 0.9999844 |

前端已验证可切换 Native Prefill/Decode 和 1/4 线程，六条内核栏控制 Roofline 选中点。页面同时读取 KV 内存和 FSM 指标。自动检查了 1280、390、320 三种宽度下的横向布局与顾问重复请求。

## API 与 Docker 本地采样

API 以 SQLite WAL 读取 5 份版本化离线证据。顾问据所选运行与 Roofline 计算说明，缓存键含证据摘要。Windows 控制台使用 8877。Docker 临时测试监听 127.0.0.1:8878，采用独立卷。容器模式验证了非 root UID、只读根文件系统、全部 capability 丢弃和 256 MiB 限额。

三次 Docker Stats 为 35.94MiB、34.98MiB、34.85MiB，最高 **35.94 MiB**，低于阶段指定的 120 MB。此数字是本机 Docker Desktop 口径。容器工件提交 dd47949c369052f190ca649f1abf84087120973d，从该提交到最终版本的 API、Dockerfile、Compose 和构建上下文规则均一致。

## 复跑

- 在项目根目录运行 Build-Wasm.ps1 -Sdk，SDK 参数传入临时目录下的 emsdk-4.0.23，得到编译物与浏览器层权重。
- 在 frontend 目录执行 npm ci 与 npm run build -- --webpack。本轮使用临时目录中已安装且锁文件一致的依赖副本完成构建。
- 分别启动 Start-Phase4.ps1 -Service api 与 Start-Phase4.ps1 -Service web。然后运行 node frontend/scripts/verify-browser.mjs 和 python verify.py --phase4。
- 可用 docker compose -p edgebench-core-phase4 up -d --build 复跑容器。浏览器和容器若同时使用，把容器 EDGEBENCH_API_PORT 设为 8878。

## 本阶段范围

浏览器完成真实单层矩阵推理和性能演示。轻量 API 与 Docker 限额在本机验证。ECS、Caddy 和外部静态托管仍属于上线验收。
