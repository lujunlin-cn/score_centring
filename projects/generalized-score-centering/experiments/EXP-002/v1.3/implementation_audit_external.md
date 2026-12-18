# External Implementation Audit — EXP-002 v1.3

2026-12-18 · GPT 独立实现审查 · TASK-050/051 follow-up

审查对象为 c23.py、gradient_c23.py、theory_review.md、report.md、protocol_freeze.md 及 RUN-001/RUN-002 的封存元数据。未修改协议或代码，也未把 smoke 当作正式实验结果。

## 总体结论

| 审查项 | 结论 |
| --- | --- |
| C23 条件计数分布 | **PASS** |
| C23 条件协方差等式 | **PASS，适用范围已限定** |
| exact-q 反例及理论收窄 | **PASS** |
| 编解码和质量守恒 | **PASS，远端 10 项测试和 1000 行压力测试均通过** |
| 随机流域隔离 | **CONDITIONAL PASS** |
| 真实全参数 C23-MC6 对照 | **NOT READY / FAIL** |
| v1.3 报告是否把 smoke 当正式收益 | **PASS** |

当前可签发的是代码和受限理论的条件审查。正式 24 题全参数运行、bootstrap、训练收益和 1.7B 结论仍不能签发。

## 1. SHA、版本和可复现依赖

- Protocol Freeze 为 9edad4d。该提交是当前实现提交的祖先。
- c23.py 和 gradient_c23.py 最近实现提交为 bd60e89c65f5e867e1057829ce489a30d104e0d5。
- 当前工作树提交为 04c88fa62028e9259ff024e18e9ed9d9d72886cf，其归档改动不改变上述两个实现文件。
- RUN-002 的 run_manifest.json 记录的代码 SHA-256 与本地文件一致。

| 文件 | SHA-256 |
| --- | --- |
| code/c23.py | be02812f1a8c69d614f8dcee2da8bfd28520abbed8422ade6dc9a76287c2abc6 |
| code/gradient_c23.py | a8a8de2a0f44e7bee3b3a060d3dcadefe75d27674d60e4e08251226963f748ba |
| theory_review.md | c2e897fccf4ae5428530b9f3927a9be7c94575cf7539683fc4842cfe12669967 |

本地环境没有安装 pytest，因此本地 pytest 命令无法执行。随后直接调用了六个测试函数、独立有理数检查和 1000 行压力脚本。RUN-002 元数据显示远端 10 项测试通过。这个差异应保留在复现记录中。

## 2. C23 条件分布和协方差等式

给定六抽的观察支持集 S，其计数 K 满足

$$
P(K=k\mid S)\propto\prod_{i\in S}\frac{q_i^{k_i}}{k_i!},
\qquad k_i\ge1,\quad\sum_i k_i=6.
$$

c23._law 使用观察到的 q_i，先除以共同最大值，再以

$$
\prod_i\frac{(q_i/q_{\max})^{k_i-1}}{k_i!}
$$

构造组合权重。因为所有 k_i≥1，除去的乘积是同一常数。该实现与条件律一致。独立有理数检查在 q=(1/2,1/3,1/6)、四抽全支持上逐组合核对通过。

make_row 将原始六抽和 23 份条件重抽使用不同的域标记。给定 S，K,T_1,...,T_23 条件独立同分布。于是

$$
\widehat K_{\rm MC}=K/6,\qquad
\widehat K_{\rm C23}=\frac{K+\sum_{j=1}^{23}T_j}{6\cdot24}
$$

均无条件无偏，并且

$$
\operatorname{Cov}(\widehat K_{\rm MC})
-\operatorname{Cov}(\widehat K_{\rm C23})
=
\frac{23}{24}\,
E\!\left[\operatorname{Cov}(K/6\mid S)\right]\succeq0.
$$

对任意固定线性梯度映射 A，差矩阵变为 AΔAᵀ，仍为半正定。该等式只覆盖同一支持集下的计数随机项。完整参数 MSE 仍须在合并所有位置、奖励系数和参数向量后直接计算，不能把每个位置的标量方差相加。

packet_codec.py 的容量计算在完整词表、六抽和 23 份条件复制下为

$$
\log_2|\mathcal C|=95.9454929744<96.
$$

远端组合编码、非法码、质量守恒和 1000 个随机行压力测试均通过。

## 3. exact-q 反例及边界

identifiability_counterexample.py 和远端结果正确复现以下反例。二元表 s=(0,1)、q=(θ,1−θ)、一次 exact-q 回传下，命中动作 0 时输出 1−q_0，命中动作 1 时输出 q_1，两种情况下都恰为目标 1−θ。风险为零。

因此，连续精确概率披露下的普遍有限消息 minimax 下界不能直接成立。theory_review.md 和 report.md 已明确撤回该 broad claim，并把 exact-q 识别能力排除在 C23 的定长载荷结论之外。这部分 PASS。

该边界不否定 C23 的受限 PSD 等式，因为 C23 解码包只含 observed support、原计数和条件计数和，没有把未命中 q_i 或 exact-q 浮点值发给解码器。它仍要求行为侧使用的 q_i 正确，并要求同一 observed support 定义不变。

## 4. 随机流隔离

c23._rng 用协议字符串、外部 key、replica、位置和域名派生独立的 SHA-256/PCG64 流。winners 与 conditional 使用不同域，复本 0 与 1 使用不同流。直接调用测试确认复现一致，复本输出不同。

这一项只能给 **CONDITIONAL PASS**。

1. API 只检查 key 是 64 位十六进制字符串，不能保证调用方把种子、题目语义哈希、主轨迹摘要和用途全部编码进 key。
2. qwen06_c23_smoke.py 对整行集合使用固定 key="6"*64，只有位置和复本分离。这是工程 smoke 的可接受简化，不能作为正式多题、多种子流隔离证据。
3. 若不同轨迹或不同任务复用相同的 key、replica、position，会复用完全相同的随机流。正式运行必须在执行前验证 key 唯一性，并把 key 映射写入 run manifest。
4. SHA-256 域分离提供确定性伪随机隔离，不构成统计独立性的形式证明。正式报告应把它称作独立派生流或可复现流。

现有测试覆盖复本重放和复本差异，没有独立断言 winners 与 conditional 两个域在多个位置上不发生重复流。域字符串已进入派生材料，静态上没有碰撞路径，但正式审计可增加域隔离回归测试。

## 5. 数值和接口未决问题

### 5.1 极端概率下溢

law 使用 float64 的相对概率权重。对观测支持包含 q=(10^{-320},1) 时，合法的极小权重直接下溢为零。脚本仍归一化成功，但实现已经删除理论上正概率的条件计数状态。故对所有正 q 精确实现条件律不能作为代码级结论。

正式实现需增加 log-weight 和 log-sum-exp、极小概率下溢门禁，或协议正概率下限。当前行为日志若远离该边界，可把它记为环境假设，不能默认为数学恒等式。

### 5.2 归一化容差

normalized 接受总和误差不超过 2×10^{-6} 后重新归一化。理论等式针对真实 q，而 C23 条件重抽实际使用归一化后的浮点行。若原始行有非零修正，条件分布和无偏性会有小偏差。报告应记录每行归一化修正的最大值、均值和分位数，并把它与 C23-MC6 MSE 分开。

### 5.3 解码器责任

gradient_c23.decode_estimate 本身不读取未见概率，这符合受限接口。它按 conditional 参数选择 copies=23 或 copies=0。调用方必须保证 packet 类型和该标志一致。错误组合会解码失败或读取错误的状态空间，正式 runner 需要加入类型标签或显式校验。

## 6. Smoke、报告和正式实验边界

报告把 RUN-001 标为 PARTIAL，明确列出以下未完成项：

- 六卡 0.6B 24 题全参数 C23-MC6 运行未执行
- 5,000 次 bootstrap 未执行
- 1.7B 全量训练未执行
- C23 尚未接入不可变 v1.2 learner release
- GPT implementation audit 尚未签发

RUN-002 的 0.6B smoke 只使用固定作者轨迹、恒奖样本和合成反对称系数。其有限非零 VJP 证明 C23 cotangent 可以进入反传，不证明真实奖励系数下的梯度 MSE、训练收益或稳定性。1.7B 单步结果只证明前反向可行。

报告在这一点上没有把 smoke 当正式收益，结论措辞合规。其 55.756 s 与 RUN-002 复测的 128.7805 s 属于不同运行记录，应在总报告中明确区分，不能合并成一个性能数字。

## 7. 最终审查结论

**代码和受限理论：PASS，附上述数值和调用方条件。**

**正式执行就绪：FAIL / NOT READY。**

在签发新的 execution freeze 前，必须完成：

1. 为每个正式位置生成唯一、可审计的 key，并测试重复 key 拒绝或报警。
2. 记录归一化修正量，增加极端概率下溢门禁或改为 log-space 权重。
3. 加入 packet 类型标记，防止 conditional 标志与载荷类型错配。
4. 在真实 0.6B 24 题开发运行中，用同一完整参数、同一奖励系数、同一输入和同一字节预算直接比较 C23 与 MC6。
5. 报告逐题、逐种子、删一题、删一种子和 bootstrap 结果。未完成时保持 PARTIAL。
6. 继续保留 exact-q 反例作为 broad minimax claim 的边界，不能恢复被撤回的普遍下界。

本文件只审查实现和证据边界，不签发正式实验或训练收益结论。

