# EXP-002 v1.5 R16b execution and confirmation-readout amendment

日期：2026-12-19

## 范围

本修订只修复 R16 的工程发布、固定轨迹读取和结果验证，不改变 v1.5 的科学输入、题单、采样分布、奖励、梯度定义、统计量、5% 严格成功标准或停止标准。R15/R16 初始失败现场继续保留。

## R16b 训练发布

- 发布目录为 `/root/work/hajimi2026/releases/gsc-v16-r16-formal2`。
- 发布包 SHA-256 为 `eb4a4578a2da2b567094ef5c7a04a2d1621a43663adf071cc70764c632004daa`。
- Git 提交为 `cdf51c1787a0580b70654e93f20a30cd140222e7`。
- 只把旧 `kv_replay.accumulate_prefix` 替换成已审查的 `fast_learner.tail_vector_b`，其余协议保持不变。
- 三个 seed 使用独立的双卡任务和同一冻结题表。每个任务启用平台自动断点续训，最多重试 20 次。

## 已发现并修复的确认入口问题

1. 旧确认入口把 `release` 误传给 R4 checkpoint selector，R16b 现在必须使用 R16b 目录、seed 和真实 `checkpoint_08/16/24/32.json` 结构。
2. R16b 恒奖励组不进入 VJP，确认收据仍必须写出全零 Gram、系数、消息、长度、成本和时间字段。
3. 重载已有 group 时必须重放并逐字节核对 `packets.json`、每个 payload 文件、长度和 SHA-256，不能只检查文件存在。
4. 统计器绑定 `confirmation_inputs.json` 的 manifest digest 和按 seed/index 的 semantic ID，缺少 coefficients、auxiliary calls 或成本收据时拒绝分析。
5. `lower 95% CI > 0.05` 继续是冻结的严格条件。浮点值落在 0.05 的机器精度邻域内按边界处理并返回 `UNRESOLVED`，用于防止浮点舍入把等于阈值放行。这不是新的研究阈值。

## 结果解释

R16b 训练收据、A32 快照、固定轨迹确认和 GPT Result Audit 分开归档。任何 preflight、首步更新、smoke 或部分题单均不构成正式实验完成，也不能改变任务状态为 `DONE`。
