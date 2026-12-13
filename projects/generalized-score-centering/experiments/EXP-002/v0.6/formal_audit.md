# EXP-002 v0.6 正式训练与统计端独立实现审查

2026-12-13 北京时间 · GPT Independent Implementation Audit · Windows `2210709731f5e972f9049e5a02b01adff6ad6a9f`。

**有条件通过。** 六条件 SGD、配对、恢复和 H1–H4 主统计量的实现符合本次冻结设计。正式发布须采用下述清单格式。在完整双模型门禁、真机证据和正式 Execution Freeze 齐备后方可启动。此审查使用本地源码和 CPU 合成数据，实机 g02 结果、六个条件和最终发现按独立结果审查另记。 [协议](spec_v0_6.md) · [门禁冻结](gate_freeze_g02.json)

## 发布核对与执行注意

- 对照 g02 冻结清单，正式入口回查的 20 个门禁代码、输入或协议文件均逐字节相同。正式 `release.json` 须按 `run_experiment.source_files()` 生成，只含 `commit` 与 `files`，本提交共 34 个文件。门禁打包记录另含 `tar_sha256` 和根目录数据、提示清单，且原门禁包缺 `precision.py` 和 `test_precision.py`。将正式清单放在代码根，部署包哈希另存，并用实际清单字节摘要传参。两端参数顺序须与 `settings()` 生成顺序一致。 [正式入口](code/run_experiment.py) · [门禁打包记录](logs/gsc06-e4bcb3f3.json)
- 当前正式入口一次使用一对设备，要求 0.6B 三条件全部校验后交接 1.7B。首节点故障时，负责执行的监督程序应检查 `attempts/*/failure.json`，处理正在等待交接的 Worker。恢复沿用相同命令、发布与排程，核对配对索引和历史。记录各阶段起止时间与峰值显存，`planning.json` 中的 `wall_s_training` 只覆盖训练步骤。完整诊断还保留初始模型、双种序列反向和梯度和，实机资源需求需另记。 [训练](code/training.py) · [聚合](code/aggregate.py)
- 主 TIM 判断使用 `local_point()` 的归一概率及同一当前参数 Jacobian 下的数值、策略和重放范数。在 `distributions()` 中，附加指标 `raw_logit_mean_norm` 使用归一后的 q 与存储的 FP32 p 相减，因此在相同权重下可出现行和量级的非零值。报告中应将这一辅助口径单独标明，主结论使用预定位置的归一值和全参数诊断。 [诊断](code/diagnostics.py)

## 独立验证

- Windows Python 3.11 运行 `py -3.11 -B -m unittest discover -s projects/generalized-score-centering/experiments/EXP-002/v0.6/code -p 'test_*.py' -v` 共 18 项通过，含跨进程恢复、更新与非有限梯度检查。独立构造 18,897 个元素，三个种子各生成 512 个唯一训练位置。穷举长度 1 至 1024 的位置划分，位置互异且段长之和等于轨迹长度。枚举 1,024 条长度 10 的空批与混合批序列，均在连续第四个空批触发前置停止。恢复从已校验日志读取连续计数。 [核验](code/verify_case.py) · [恢复](code/recovery_gate.py)
- A/B 从同一组采样结果和分布对象累加独立梯度，保留零优势组的有效长度。目标按八个因果历史完整的反向区段以 FP32 累积。每步所有有效 Token 总数作唯一归一分母，裁剪、无动量 SGD 和投回 BF16 后分别记录变化。配对 checkpoint 在两臂文件写入后发布，按更新日志摘要、权重、token 与 q 摘要检查。 [目标](code/objective.py) · [配对训练](code/training.py)
- CPU 合成向量检验采用 NumPy `default_rng(1234)`、每题八条、每条五个位置、六维参数。按 2+2 与 4+4 分层，独立计算完整和局部能量、三基线、留出目标和平均梯度向量平方范数，以 `random.Random(5)` 配对重抽 1,000 次。每种规模 13 个统计序列的点值、标准差和 95% 百分位区间最大绝对误差分别为 `5.33e-15` 和 `8.89e-15`。相对方差差的有效重抽数为 729 和 995。无变异重抽按规则排除。H2 主量与精度规划点估计相符。 [统计实现](code/analysis_metrics.py) · [精度规划](code/precision.py)
- 附加 CPU 检验用随机初始化的微型双层 Qwen3、两条长度 4 和 3 的合成轨迹，在同一检查点比较两种完整梯度能量。Windows Transformers 4.53.2 的动态缓存迭代返回二元组，原代码针对 Ascend 环境 5.5.4 的三元组，直接运行在缓存解包处报错。仅在内存里按二元组解包后，四项结果与独立直接 log-probability 求导的最大相对差为 `1.04e-7` 以内。此对照只检验数值路径，线上冻结环境和代码的实际可用性由设备门禁验证。

H2 和 H3 的局部分层大小只有 4+4 或 2+2，重抽区间仅用于探索和规划。H4 使用 1.7B A 的 lag 0 与 64。主条件 0.6B A lag 64 至少两个种子须在两个空间均可辨。`tim_passed` 单项仅表示该判据，进入 EXP-003 仍需核对主量可估、正式测量成本和独立结果审查。
