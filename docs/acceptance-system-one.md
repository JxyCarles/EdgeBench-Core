# S3 · 本地 System One 批量决策接口

## 请求与响应

`POST /v1/systemone` 使用一份文本 state 和一个有名称的问题字典。服务在本机使用 SmolLM2-135M Q4、四线程和 FP16 KV。每个 HTTP 批次启动一次原生进程并共享前缀。score 返回按档位计算的期望值，choice 返回最高概率的候选名，二者都返回完整分布和最大概率。noul 返回 Yes 概率。usage 中 shared_prefix_tokens 记录输入前缀长度，prefix_steps 记录实际前向步数（可含空上下文校准），latency_ms 为原生推理时间。

本机 API 最多同时执行 1 批，实例忙时返回 429；每批上限 16 题，每题的共享状态加题尾上限 2048 token。模型、运行器或分词器缺失返回 503；超出原生执行时限返回 504；无效问题结构、模型名或 token 预算返回 422。服务启动时可仅提供既有离线指标功能。

## 本地复现

1. 在 EdgeBench-Core 运行 `./Build-Local.ps1 -BuildOnly`，确认 build/eb-systemone.exe 与 weights/smollm2-q4.ebm 存在。
2. 使用含 fastapi、uvicorn 和 tokenizers 的本地 Python，设置 `EDGEBENCH_SYSTEMONE_TOKENIZER` 为同源 checkpoint 的 tokenizer.json 的绝对路径。可用 `EDGEBENCH_SYSTEMONE_RUNNER` 指定独立构建的可执行文件。
3. 在仓库根目录运行 `python -m uvicorn backend.app:app --host 127.0.0.1 --port 8877`。
4. 运行 `python tools/check_system_one_http.py --url http://127.0.0.1:8877/v1/systemone --output artifacts/system_one_http.json`。该命令使用合成维护问题，分别以 raw、null_cal、cyclic 发送涵盖全部原语的真实请求，并测试四种非法请求。

[HTTP 逐次响应和计时](../artifacts/system_one_http.json) 包含相同三问在不同校准模式下的原生时间和 HTTP 全程时间。单次采样适合确认集成与计时边界，不能代替服务延迟分位数测量。S2 的 Q4 三选一路由只有 10/30，这里的 HTTP 成功表示协议与本地推理路径可用；业务决策仍以消费方各自的证据、校验和回退为准。

[同源 30 题与前缀复用验收](acceptance-s2-eval.md)


## 轻量容器默认配置

实跑临时 Docker 容器，使用 UID/GID 10001、只读根文件系统、全部 capabilities 移除、256 MiB 限额。/healthz 返回正常，未配置本地模型时 /v1/systemone 返回 503，单次空闲采样 39.16 MiB。该数值只描述默认离线展示服务。[容器采样](../artifacts/system_one_container.json)

## 三仓实际联调

- EdgePulse 提交 b66c885。设置 EDGEPULSE_SYSTEMONE_URL 指向回环 API 后，从 POST /api/runs 触发未知故障。真实模型调用约 804 ms，返回严重度和升级概率，随后仍进入原慢路径。该次慢路径用测试替身模拟不可用，诊断保持 insufficient。关闭配置后 verify.py 20/20、eval.py 50/50。
- TraceForge-Gateway 提交 d64f2ea，测试隔离修正提交 ecb4a22。设置 TRACEFORGE_SYSTEMONE_URL 后，MCP 只读调用的真实模型建议约 729 ms，独立咨询请求约 732 ms。测试日志触发既有污点规则，写请求被人工审批门禁拦截。模型在该条日志上的风险概率约 0.27，因此其输出仅用于建议。关闭配置后 verify.py 22/22 并重新导出安全审计。
- 两个消费方使用 1.5 秒套接字超时，并验证了超时、非法响应和关闭配置。上游仅收到本地提取的结构化字段。这里的耗时来自单次真实请求。

[跨仓联调原始响应](../artifacts/system_one_consumers.json)

## 最终回归

Release 与关闭 AVX2 的构建分别通过 6/6 CTest。重新构建 WASM 后实跑 Chrome 1/4 线程 SIMD、现有页面/API 和三种窗口宽度，verify.py --phase4 退出码为 0。浏览器记录对应 S3 实现提交 5624d19。本轮范围截至 S3。
