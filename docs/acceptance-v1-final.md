# EdgeBench-Core V1.0 终局验收

受验源码提交 `90f2e84789aeac7699aa6fdc8669cabf39e71fbe`。在干净工作树开始构建和回归。验收报告与实测工件随后单独提交。

## 看板与兼容性

- 「30 层整模型量化对比」展示 FP32、Q8、Q4 的单线程和四线程结果，含 TTFT、greedy、固定输入吞吐和有采样的 llama.cpp 对照。固定输入与 llama.cpp 吞吐显示采样中位数。
- 「FSM 字段顺序消融」展示四组的 JSON 合规率、工具准确率、预测分布和掩码 P50/P95。
- 「System One (Jev) 决策实验室」展示五组对照及额外 Q4 组，包含准确率、ECE、Brier 和平均每题耗时。308-token 实验的 2.36× 使用包含进程启动的全程中位数。折叠的 choice、score、noul 输出来自首轮复用实测。
- 三份可选工件通过 SQLite 和 `/api/data` 提供，缺失时显示对应空态。临时 SQLite 实测五份 → 八份 → 五份，移除后清理过期可选行，原始工件哈希和顾问缓存保持一致。Chrome 验证原有顾问和 SIMD 功能，独立 HTTP 回归用真实 Q4 验证三种校准各一批三题及四种非法请求。

## 回归结果

| 验收 | 实际结果 |
|---|---|
| 原生 Release | 构建成功，CTest 6/6 |
| 禁用 AVX2 的 Release | 构建成功，CTest 6/6 |
| Next.js Release | Webpack 生产构建成功 |
| Chrome 自动化 | 1280、390、320 三个宽度均无整页横向溢出。核对 API 与原始工件、三个新模块和折叠输出，实跑 1/4 线程 WASM SIMD |
| 既有接口 | /healthz 使用 WAL，/api/data 保留核心数据集，/api/advice 验证错误路径及缓存，/v1/systemone 真实推理请求成功 |
| Docker | 用户 10001:10001，只读根文件系统，移除全部 capabilities，限额 256 MiB。八份工件可读，三次采样 38.23、38.06、38.05 MiB |
| `verify.py --phase4` | 四阶段工件验收通过 |

浏览器验收记录绑定实测源码版本、三个实验数据摘要、WASM 字节与截图摘要。后续只提交文档和验收证据时，验证器检查受验提交与当前源码一致。

[浏览器实测](../artifacts/wasm_browser.json) · [巡检截图](../artifacts/phase4-ui.png) · [容器样本](../artifacts/v1-container.json) · [原生 CTest](../artifacts/v1-native-ctest.log) · [标量 CTest](../artifacts/v1-scalar-ctest.log) · [Next.js 构建](../artifacts/v1-next.log) · [Phase 4 回归](../artifacts/v1-browser.log) · [System One HTTP](../artifacts/v1-system-one-http.json)

