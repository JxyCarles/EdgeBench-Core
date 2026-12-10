# S1 原生决策内核验收

Release CTest 6/6。Q4、FP16 KV、四线程，15 token 前缀跨过 16 token 页边界后回退，全词表 49152 个 logits 与重新前向的最大绝对误差为 0。三种 KV 精度分别用两层缓存反复截断、追加与跨页 attention，测试跟踪普通及对齐 C++ 堆分配，计数为 0。

原 append 在每次写到页首时递增物理页编号，简单回退逻辑游标会重复分配页号。现在同一层同一逻辑页首次关联物理页后持续复用，truncate 只缩短有效长度，rewind 同步更新 RoPE 使用的位置。满页后的旧数据仅在重写并进入有效长度后可见。

eb-systemone WEIGHTS 从标准输入读取一批空白分隔的预分词数据。顺序为 calibration、temperature、reuse(0/1)、prefix、null_prefix、问题数，随后每题为 type、labels、排列数以及各排列的 tail。每个 token 列表都从其长度开始。choice 的第 r 个 tail 按循环左移 r 位重排选项；slot 标签保持原位，内核按原身份汇总。noul 的标签顺序为 No/Yes。score 的标签是从 0 起的有序档。空上下文校准会独立执行 null_prefix 前向。推理期间仅 suffix 的最后一个 token 求全词表 logits，无生成循环。每题返回分布、最大概率位置、档位期望和耗时，整批输出前缀/题尾实际前向 token 数与计时。

单元测试包含温度缩放数值、全量概率归一、相同前缀的空校准给出均匀分布、越界 rewind 拒绝及复用开关分布一致。原 build 中 eb-fsm 正由其他进程使用，验收在独立 build/s1 Release 目录运行。
