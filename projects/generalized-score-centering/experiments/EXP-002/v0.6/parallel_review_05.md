# EXP-002 v0.6 初始策略 logits 缓存独立增量审查 05

2026-12-14，北京时间。独立 GPT Implementation Audit。按根目录 AGENTS.md、[v0.6 冻结规范](spec_v0_6.md)和[审查 04](parallel_review_04.md)复核从 `6837ca77b7792b6eb24f238f2621007942bcf6eb` 到 `0fef241fd1d02c38c73de65982903e27d1944be0` 的可执行发布增量。

**实现审查 PASS。** 适用清单 `release.json` 的 SHA-256 为 `f024f531e570400b9e8fd19ee4a45be27d79a9676ff00128b8a9ee15105c12eb`。本地逐位对照和错误注入通过。采用决策须结合目标 910B2 的冷缓存、命中及实际跨检查点计时，再将所选版本纳入双端 Execution Freeze。现有审查证据覆盖本地实现，NPU 逐位等价、显存峰值和三进程总主存峰值仍待真机记录。

## 发布边界

按两个提交的 Git blob 分别重建原生发布清单，基点 114 项、候选 115 项。候选的 108 个 Python 模块均通过编译和本地工程依赖检查。工作树按 LF 规范化后逐项匹配候选。下表列出发布内容中全部六项差异。打包脚本新增 frozen_logits 模块，测试辅助模块仍为 19 个。[打包程序](package_formal.py)

| 发布文件 | SHA-256 |
|---|---|
| code/frozen_logits.py | 10257d14cc5f9bff463b8c9af4ca9e5b74237b2c3d39525301b8e815a4986fa6 |
| code/large_training.py | bac3a5098c8f0d4a0e3d58ba612e64f23f12422fd5c5c6e981c0a3d1070786da |
| code/paired_distributions.py | 6ca679f965603c75e29e31c7d9363ff2fb2ad56f463edbcf711e94425d321626 |
| code/parallel_diagnostics.py | be5ca36e4b9900c457030f4692bf8e27091fde6681ff94ceef53dfa0d09544ba |
| code/probe_paired_distributions.py | 1aa86a0c7813637d7b82d38f7aeaa1d4cdb838ec2e23194ceaab8a6f23317fbf |
| code/test_paired_distributions.py | e8948ade8cf7fae09beef9af07ed321ecdc2a3fbb59d13268fc2b8f9b29152b2 |

## 正式入口、独立重放和冻结一致性

1. 0.6B 每个种子和训练臂各自持有一个冻结模型及 CPU 缓存实例。A 的 shared0、A16、A64 共用该进程冻结模型，B 的 B16、B64 共用另一实例。重启后重新构造。1.7B 计划中 `frozen_logits` 明确为 null，运行入口调用 `kernels(pair)`，默认缓存为空。双机计划均纳入原有发布和冻结校验。[0.6B 路径](engineering/parallel_diagnostics.py) · [1.7B 路径](engineering/large_training.py)
2. 复用对象仅为初始策略的原始 logits。两个 int64 通道的完整提示和响应包含填充尾部，作为两个分离字节串构成字典键。缓存要求同一对象、eval、冻结参数以及全部参数和缓冲区的设备、类型、地址和版本相同。命中时逐块复核 SHA-256。旧模型、内容损坏及版本变化会报错。正常 checkpoint 恢复只覆盖当前模型。冻结对象指纹的适用前提是工程既有的权重哈希及常规张量版本管理。
3. 保存前逐元素检查 FP32→BF16→FP32 的整数位模式，任一值无法还原时保留整块 FP32。完整概率门禁通过后才发布缓存。每次命中仍在原设备以原 [2, vocab] 形状重算概率。当前学习器可微 logits、当前模型独立增量重放、实际 detached q 和九列 FP64 统计仍逐次计算。采样、训练梯度、分段 VJP、HT 位置、校准留出及 Bootstrap 规则均沿用原入口。[存储实现](engineering/frozen_logits.py) · [分布计算](engineering/paired_distributions.py)

## 本地独立测试

- Windows、Python 3.11。以 unittest 加载 `test_paired_distributions`、`test_adapted_diagnostics`、`test_parallel_diagnostics`、`test_large_training`、`test_parallel_freeze`、`test_parallel_cases`、`test_paired_training`。78 项共耗时 35.050 秒，77 项通过，1 项 Linux flock 在 Windows 跳过。覆盖提示和通道尾部改变、共享存储拒绝、初始权重变化、损坏、非有限概率、容量不足、未通过门禁时无条目及独立当前模型重放次数。
- 独立 CPU 集成对照采用两层微型 Qwen3 BF16、宽度二、通道长度 9 和 5、每通道四个 HT 位置。使用原始 `diagnostics.measure_part`、`parallel_diagnostics.kernels` 和可微 block_replay，CPU 上采用单位置解码和直接执行图函数。先比较初始冷缓存，再用合成有限梯度驱动一次真实 `TrialLearner.step`，保存和重载后分别比较有位置与无位置两条热路径。实测 master 更新 L2 为 0.00249999948，BF16 一项变化。三次对照的完整指标序列化结果和 50 份 FP32 总梯度及奖励梯度累计张量均逐字节相同，有位置的两次比较各含 32 份概率数组。缓存统计一次未命中、两次命中。额外核验不同对象和原地缓冲区版本变化均遭拒绝。
- 穷举 65,280 种有限 BF16 位模式，转换到 FP32 后打包和解包均逐位相同。按正式 [8, 2, 151936] 构造含负零的块，另插入一个无法由 BF16 精确表达的值。前者占 4,861,952 字节，后者占 9,723,904 字节，回读逐位一致。预算设为恰好一块时，第二个不同键被拒绝存入，原条目保留。

## 主存与设备边界

每臂每种子 32 组 × 4 微批，最长各 1,024 位置。全量 BF16 张量载荷为 `128 × 1024 × 2 × 151936 × 2` 字节，即 74.1875 GiB。每台三进程为 222.5625 GiB。全 FP32 理论需求 148.375 GiB/进程，超过容量时只保留已容纳条目，后续未命中走原始重算。80 GiB 限制针对已存张量载荷，三进程合计最高 240 GiB，按执行方提供的主机 cgroup 960 GiB 计占 25%。

`store` 在整条微批计算完后才按容量准入。故每进程还可能暂持最长约 1.1592 GiB 的待准入 FP32 块，另有键、摘要、字典、CPU 工作队列、模型、梯度、分配器及运行时开销。每进程 80 GiB 不能作为 RSS 上限。已存快照均由 CPU 张量持有，命中时按八位置解包，单块 FP32 设备输入上限约 9.2734 MiB。这个数字只表示解包块数据，整体显存仍由完整可微前向、KV、概率工作区和 VJP 等共同决定。正式三进程内存和吞吐记录需来自目标机。

[真机对照入口](engineering/probe_paired_distributions.py) 的 `--cache` 使用同一实现的无缓存调用为对照，覆盖初始和恢复后的首次及再次访问。评估跨检查点净收益时应计入首次打包与摘要开销。全命中时每种子 A 可省去 256 个初始策略微批重算，B 可省去 128 个，合计最多 384 个。另有独立当前策略重放和完整梯度计算，单项加速比例不能直接换算为整轮加速。
