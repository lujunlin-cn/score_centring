# EXP-001 v0.2 独立代码审查

2026-12-10 · **APPROVED** · GPT 独立实现复核

- 受审代码提交为 `5bf1e5c27071095ff50d291e7a3720ed18368413`，代码 Git tree 为 `e8bc0d8253de0ae3e041697f9a2f1ba675ccac52`。
- v0.2 规范的 SHA-256 为 `733e2688bdc295d58a70ddae5bcbd6c5a5f133762f186264f52662e04f1833ae`，与 Protocol Freeze 一致。 [规范](../../../spec.md) · [Protocol Freeze](../../../protocol_freeze.md)
- 审核对象包括精确枚举、线性代数、比较断言、正式入口与九个实验各自的测试入口。复核了受审提交在单卡昇腾 910B2 主机上的原始日志，10 个 Python 文件通过静态检查，3 项基础 Smoke Test 通过。 [静态检查](../logs/static_check_5bf1e5c.log) · [Smoke Test](../logs/smoke_test_5bf1e5c.log)

## 逐项实现复核

- **P0** 使用独立的 Bernoulli 输入、Score 和奖励表。逐轨迹计算估计量关于 $B$ 的系数，再对其加权求矩。审核确认 $B=11/2$ 的二阶矩参考值为 $85/8$，方差为 $83/8$。 [baselines.py](../code/implementation/baselines.py)
- **P1** 用动作奖励基构造约束矩阵，独立从协方差计算右端，再精确求解。缺失支持方向的核基是第三动作指示，受限奖励类的核是公共平移。非零平移造成 DF1 均值偏离。 [linear_cases.py](../code/implementation/linear_cases.py)
- **P2** 对矩阵映射做有理行消元，对 $T$ 的标准基求 $BS+\lambda p$ 并复核重建。核基检查支持 $B$ 的非唯一性与 $(BS,\lambda)$ 的唯一性。降秩反例通过增广矩阵秩区分。 [linear_cases.py](../code/implementation/linear_cases.py)
- **P3** 按状态计算矩、两个最优向量以及相应梯度的统计量，比较两条二次恒等式的系数。副例核对零梯度与非零目标协方差。 [variance_cases.py](../code/implementation/variance_cases.py)
- **P4a–P4c** 分别由完整轨迹和前缀分组计算恒等式两侧。P4c 用 $(1,\sqrt{2})$ 基的有理系数记录奖励及梯度，协方差使用精确 $R^2$。每组检查条件 Score 均值与 $R^2$ 可测性。 [variance_cases.py](../code/implementation/variance_cases.py)
- **P5a–P5b** 从每条轨迹计算局部目标和完整方差的系数，再分别解最优 $B$。P5a 使用抽象符号鞅差。独立复核 P5b 的局部和完整目标给出的驻点分别为 $29/50$ 与 $4/25$。 [baselines.py](../code/implementation/baselines.py)

## 修正和停止条件

初版 `5a226be154ed74d90aa47841c903c71b69ead8ec` 在 RUN-001 子目录运行 Git 时，把仓库根目录相对路径直接交给 `git status`。独立路径探针表明该写法匹配零文件，带 `:(top)` 的写法命中目标。受审提交使用仓库根路径语义并显式检查全部未跟踪源文件。此修正关闭了脏工作树可能被误归到受审代码的问题。 [runner.py](../code/implementation/runner.py)

独立构造的三个非协议用例验证了正式入口的控制流。强制触发精确比较不符后，入口归档先前通过项、失败项、错误和失败时保存的计算明细，将后续用例留为 `BLOCKED`，并返回非零退出码。同一输出位置的再次写入被拒绝。

代码检查确认依赖范围为 Python 标准库与本地模块，设备查询用于记录主机配置，完整枚举使用 CPU。有理数比较直接判定一致性，浮点独立复算采用 `1e-12` 容差。

本审查批准受审提交进入 Execution Freeze 和正式执行。P0–P5 的正式结果状态待原始运行产物和独立 Result Audit 确认。
