# EXP-001 RUN-001 独立结果审查

2026-12-10 · GPT Result Audit · **VERIFIED**

P0、P1、P2、P3、P4a、P4b、P4c、P5a 和 P5b 的正式结果与 v0.2 一致。RUN-001 状态为 **COMPLETE**，进程退出码为 0。独立复算使用 Python 标准库 `fractions.Fraction`，直接从冻结输入生成有限状态和约束，未导入实验实现。 [冻结协议](spec.md) · [运行清单](runs/RUN-001/run_manifest.json) · [精确结果](runs/RUN-001/verification/exact_results.json)

## 运行与归档核对

- 正式记录中的提交为 `5bf1e5c27071095ff50d291e7a3720ed18368413`，代码 Git tree 为 `e8bc0d8253de0ae3e041697f9a2f1ba675ccac52`，均与独立代码审查批准记录一致。重新计算的 10 个源文件 SHA-256 与清单及对应提交中的 Git blob 内容一致。协议 SHA-256 为 `733e2688bdc295d58a70ddae5bcbd6c5a5f133762f186264f52662e04f1833ae`。 [代码审查](runs/RUN-001/verification/implementation_audit.md) · [Execution Freeze](runs/RUN-001/verification/execution_freeze.json)
- Execution Freeze 于北京时间 11:38:42 记录。冻结字段与正式清单一致。正式执行于 11:39:55 启动，运行约 0.237 秒。记录的主机配置为 Kunpeng-920、Linux aarch64、Python 3.12.13，设备预检识别一张 Huawei Ascend 910B2。枚举设备为 CPU。硬件型号和卡数的本次审查依据为冻结记录与代码中的 `npu-smi info` 预检。 [运行清单](runs/RUN-001/run_manifest.json) · [设备预检与入口](runs/RUN-001/code/implementation/runner.py)
- 日志中的九个 START 与 CONFIRMED 事件按冻结顺序出现，比较计数逐项与 CSV 一致。3,748 项精确比较误差为零。68 项浮点交叉检查的最大绝对误差为 `3.552713678800501e-15`，低于冻结容差 `1e-12`。正式错误日志有 0 字节，复跑测试日志记录 12 项通过。 [指标](runs/RUN-001/metrics.csv) · [执行日志](runs/RUN-001/logs/execution.log) · [错误日志](runs/RUN-001/logs/error.log) · [复跑测试](runs/RUN-001/logs/reproduction_tests.log)

## 独立复算

基线二次目标以 $B=-1,0,1$ 逐轨迹求值后插值，并通过正二次项与导数确定极小值。方差用独立样本的成对梯度差计算。矩阵见证使用自由坐标与直接乘法复核，条件协方差按前缀重新分组计算。下列各项与精确归档一致。

- **P0**。四轨迹概率均为 $1/4$。按 $(00,01,10,11)$，梯度为 $(B,0,0,2-B)$，均值恒为 $1/2$。$B=0\to11/2$ 时，局部目标 $51/2\to83/8$，完整二阶矩 $1\to85/8$，完整方差 $3/4\to83/8$。完整方差的最小点为 $B=1$。 [基线计算](runs/RUN-001/code/implementation/baselines.py) · [P0 归档](runs/RUN-001/verification/exact_results.json)
- **P1**。独立构造各奖励基的约束系数和右端，并重算逐动作梯度和矩。满支撑时对角系数均非零，唯一解为 $T_v=e_v-q$。第三动作缺失时，其坐标为自由方向。对零均值奖励的受限系统，核为公共平移，约束矩阵有非零二阶主子式。归档代表解的 $q$ 均值为 $(1/5,3/10,-1/2)$，验证非零公共平移会违反 DF1。 [线性实现](runs/RUN-001/code/implementation/linear_cases.py) · [P1 归档](runs/RUN-001/verification/exact_results.json)
- **P2**。Part A 的两个独立行方向与 $p^TS=0$ 给出 $\operatorname{rank}S=2$。检查了维数分别为 $8,8,8$ 的 $K$、$\{BS\}$ 和 $K_0$，以及 12 个标准基目标的重建与分量。由于 $p\cdot p=19/50$ 且 $p^TS=0$，$\lambda$ 与 $BS$ 唯一。存档的 $M\ne I$ 对每个 $s_v$ 的作用与 $I$ 相同。Part B 的 $T=(0,1,-1)$ 满足 $p^TT=0$，其第三分量证实其在 $\{Bs\}$ 之外。 [线性实现](runs/RUN-001/code/implementation/linear_cases.py) · [P2 归档](runs/RUN-001/verification/exact_results.json)
- **P3**。$E[R]=1$，$E[R^2]=5/3$，$\operatorname{Var}(R)=2/3$。二阶矩最优 $c^*=(4/5,1/5)$，二阶矩 $8/15$、方差 $112/225$。方差最优 $c_{\rm var}=(1,0)$，二阶矩 $2/3$、方差 $4/9$。方差差为 $4/75$，$c^*$ 的均值偏移为 $-(4/5,1/5)$。二阶矩和方差相对于各自最优点的二次项权重分别为 $5/3$ 和 $2/3$。双动作见证的估计量恒为零，协方差目标为 $(1/2,-1/2)$。 [方差实现](runs/RUN-001/code/implementation/variance_cases.py) · [P3 归档](runs/RUN-001/verification/exact_results.json)
- **P4a–P4c**。分别核对了 4、4、6 条轨迹，以及按 $h_2$ 条件分组后的协方差。P4a 恒等式两侧均为 $-1/2$，对角项和为 $1$，完整二阶矩为零。P4b 与 P4c 两侧均为零。P4b 各前缀内的 $R^2$ 为常数。P4c 在每个前缀下都有 $R^2=1$ 和 $2$ 的正概率轨迹，各前缀的条件协方差均为零。P4c 的奖励与梯度用 $1,\sqrt2$ 基的有理系数核对。 [条件协方差实现](runs/RUN-001/code/implementation/variance_cases.py) · [P4 归档](runs/RUN-001/verification/exact_results.json)
- **P5a**。依次核对了 $(++,+-,-+,--)$ 上的抽象鞅差和 $(-2B,0,0,2B)$。局部最优点 $B=1/2$，完整方差最优点 $B=0$。$B=0\to1/2$ 时，局部目标 $1\to1/2$，完整方差 $0\to1/2$。 [基线计算](runs/RUN-001/code/implementation/baselines.py) · [P5a 归档](runs/RUN-001/verification/exact_results.json)
- **P5b**。四轨迹概率为 $(9,21,21,49)/100$，均值恒为 $-21/125$。局部目标的最优点 $B=29/50=0.58$，完整方差的最优点 $B=4/25=0.16$。$B=0\to29/50$ 时，局部目标 $0.2436\to0.102312$，完整方差 $0.038976\to0.102312$。完整方差的最小值为 $441/15625=0.028224$。非零 TIM 的构造同样具有方向反转。 [基线计算](runs/RUN-001/code/implementation/baselines.py) · [P5b 归档](runs/RUN-001/verification/exact_results.json)

## 结论范围

逐 Token 唯一性取决于测试奖励类和支持集。P2 的冗余位于矩阵参数 $B$ 的核。仅施加聚合约束时，逐轨迹保持聚合估计量的 Token 间补偿来自 Research Idea §3.1 命题 4(b)–(c) 的理论推导，超出 P1/P2 的数值检验范围。 [Research Idea](../../idea.md)

P3、P4 和 P5 分别给出两个最优目标可有不同解、跨项可非零、局部与完整目标可反向变化的有限维见证。P4c 还给出了前缀可测性的非必要性。非零 TIM 情形的 P5b 支持相同的存在性结论。真实 LLM 的跨 Token 效应量、训练收益、候选算法的可实现性与新颖性均待各自证据。 [Research Proposal](../../research_proposal.md) · [正式报告](runs/RUN-001/report.md)

## 审计所用产物 SHA-256

- `run_manifest.json` · `2c283a268e3c0b918172e371bce4a53881ce82d868eabc5ca92e10c3660f65c6`
- `verification/execution_freeze.json` · `d388d46e1e1d26310a8c697ad4debf1db498d71b4868dd23abb5e94999e4a353`
- `metrics.csv` · `db5220f23ae3cfac0c3bbc8281924b2db7d9676b470fa3fcf582f45a668d9f83`
- `verification/exact_results.json` · `65e3baa0dce6031732c97d0d0cf7a45575204459310c45b3901c0b144a159c4a`
- `logs/execution.log` · `74a8c64e34729d5e61d2b5bf716444f029d9deccbc5e4aeba9d1a5c56fd34bc7`
- `logs/error.log` · `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`
- `logs/reproduction_tests.log` · `2882d9c198f64f73c6904cd252f405d30df72e7e5b32ce9ac7300ece1af9d06f`
