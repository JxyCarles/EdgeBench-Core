# D2 · 字段顺序与工具选择

同一份 SmolLM2-135M-Instruct FP32 权重，原生 C++ 前向、四线程、FP32 KV、greedy，最多 256 个输出 token。每组使用 Phase 3 的同一批 30 个英文意图，每类 10 题。四组共 120 条输出，题目、期望工具、预测、生成文本、停止原因、token ID 与逐步掩码耗时均保存在[原始数据](../artifacts/fsm_ablation.json)。

| 组别 | 可解析 JSON | 符合约束 | 工具正确 | 预测数（实时 / 历史 / 手册 / 无效） | 掩码 P50 / P95（µs） |
|---|---:|---:|---:|---|---:|
| bare | 0/30 | 0/30 | 0/30 | 0 / 0 / 0 / 30 | — |
| fsm_tool_first | 30/30 | 30/30 | 12/30 | 27 / 1 / 2 / 0 | 4.60 / 26.30 |
| fsm_reason_first | 30/30 | 30/30 | 10/30 | 15 / 2 / 13 / 0 | 4.60 / 29.00 |
| fsm_reason_first_1shot | 30/30 | 30/30 | 10/30 | 0 / 0 / 30 / 0 | 5.00 / 30.90 |

由工具在前改为理由在前，同题逐条比较有 5 题由错变对、7 题由对变错。理由在前再加入一个示例，有 4 题由错变对、4 题由对变错。正确率以全部 30 题为分母，无效输出计错。掩码延迟按全部生成 token 汇总，不含建索引、模型前向或选词耗时。

## 对照设计

- 三个零样本组使用完全相同的 token 化提示。原 Phase 3 的系统提示展示了 tool-first JSON 模板；本次用同一份不指定键顺序的系统提示，历史 11/30 属于另一次实验。
- 单示例组在同一系统提示后插入一个风扇滤网手册的问答，演示 reason-first 与 search_runbook。系统提示描述全部三种工具。这个示例同时改变提示长度和工具先验，因此仅支持对该具体示例的结论。
- 语法使用同一套 reason 长度、转义、工具枚举与 confidence 边界。键顺序由 ToolGrammar 构造时决定。TokenMask 预先将完整分词片段映射到后继状态。默认 batch 保持旧接口，--fsm-only 供新增组跳过重复的 bare 生成。
- 测试覆盖两种字段顺序、空理由、错误工具、截断、多余文本及跨字段的多字符 token。此实验只覆盖一个模型、一套 30 题及一种单示例，不支持对其它模型或提示的推广。

## 本地复现

在编译好的实验源码版本，使用可加载本地 tokenizer 和 jsonschema 的 Python 环境运行下列命令。TOKENIZER 指向同源 checkpoint 的本地目录。

```powershell
$env:EB_CPU_MODEL = (Get-ItemPropertyValue 'HKLM:/HARDWARE/DESCRIPTION/System/CentralProcessor/0' -Name ProcessorNameString).Trim()
python tools/bench_fsm_ablation.py --runner build/eb-fsm.exe --weights weights/smollm2-fp32.ebm --tokenizer $env:TOKENIZER --output artifacts/fsm_ablation.json
```

实验代码提交：e5567749950bb52d1a374aa806c4c4da174bdd87.
