# Research Proposal V2 — Generalized Score Centering under Training–Inference Mismatch

**状态**：GPT 独立审查后修订稿；等待 Human 批准数学预实验。
**版本**：V2.0（对应 `idea.md` V1.2 与 `experiments/EXP-001/spec.md` v0.2）。
**本轮范围**：理论边界审查与 CPU 精确枚举准备；未运行代码、未训练模型、未产生实验结果。

## 0. 审计结论

Claude 的 V1.1 有实质性问题，不能直接进入预实验。GPT 复核后已修订以下事项：

1. 聚合保持条件只能推出总和逐点相等，不能推出每个 token 分量分别相等。
2. Doob 投影是给定信息集下的 oracle control variate；不能与 $b(h_t)x_t$ 形式的 Score baseline 或精确 critic 直接等同。
3. 任意动作依赖乘法、分数归一化和裁剪不自动保持 DF1；重新中心化会改变 estimand。
4. 混合测度公式必须包含权重归一化常数，不能将 clipped TIS 权重当成原始 RN 导数。
5. P5a 逐点值和 P5b 单步目标数值已修正。
6. 06 号论文明确以 TIM / policy staleness 为背景，不能标注为“无 TIM”。

**当前结论**：四个研究切入点仍值得保留，但尚未证明存在可实现且新颖的改进算法。当前允许推进的仅是有限维数学预实验；不批准 LLM 训练实验。

## 1. 研究问题与范围

主线：在 Training–Inference Mismatch 下，刻画 Score Centering 的可行估计器类及其统计边界。

四个研究切入点：

1. 加性中心化项的唯一性：明确唯一性依赖的奖励类、信息结构和 estimand。
2. 扩大估计器函数空间：区分奖励侧、分数侧、测度侧及聚合约束，避免把改变 estimand 的变换误称为无偏推广。
3. 非参数统计属性：由 $q$ 的观测模型决定，不能预先判定。
4. 完整梯度方差：区分严格 SC 类与一般鞅差控制变量类，显式保留跨 Token 协方差。

偏差约束下最小化方差仅作为最低优先级拓展，不作为核心创新。

## 2. 已复核的数学命题

### 2.1 Score Centering 的目标

令 $s_t=\nabla_\theta\log p_\theta(y_t\mid h_t)$，$\bar s_t=E_q[s_t\mid h_t]$，$x_t=s_t-\bar s_t$。则
$$E_q[x_t\mid h_t]=0,\qquad E_q[R x_t\mid h_t]=\operatorname{Cov}_q(R,s_t\mid h_t).$$
因此 SC 估计的是采样分布下的协方差目标 T2，不自动等于真实策略梯度 T1。

### 2.2 逐 Token 刚性

在固定前缀、$T(h,a)$ 奖励无关、奖励测试类允许任意有界动作函数、且要求对所有这些奖励保持条件协方差 estimand 时，逐动作测试函数推出
$$T(h,a)=s(h,a)-E_q[s\mid h].$$
这是指定公理下的类刻画，不是一般任意估计器都唯一。

### 2.3 聚合保持

若仅要求聚合估计量对所有有界序列奖励保持 T2，则推出
$$\sum_t(T_t-\tilde s_t)=0\quad q\text{-a.s.}$$
这意味着聚合样本估计量相同；token 分解可有 gauge 非唯一性。若奖励类受限，结论会变弱。

### 2.4 奖励侧变换

对 $x_t=s_t-\bar s_t$ 和前缀可测 baseline $b(h_t)$：
$$E_q[(R-b(h_t))x_t\mid h_t]=\operatorname{Cov}_q(R,s_t\mid h_t).$$
该恒等式来自 $E_q[x_t\mid h_t]=0$，不要求 $E[R-b\mid h_t]=0$。动作依赖变换只有在相应条件协方差为零时才满足 DF1。

### 2.5 完整梯度方差

对 $\hat g=\sum_t R x_t$，$x_t$ 为适应于 $h_{t+1}$ 的鞅差，有
$$E_q[R^2 x_t^\top x_u]=E_q[x_t^\top\operatorname{Cov}_q(R^2,x_u\mid h_u)],\quad t<u.$$
$R^2$ 对 $h_u$ 可测是跨项消失的充分条件，不是必要条件。局部二阶矩最小化与完整梯度方差最小化可能方向相反。

### 2.6 必须保持的理论边界

- $c^*=E[R^2s]/E[R^2]$ 是二阶矩最优，不自动是方差最优。
- 一般鞅差类 $x_t\in\mathcal M_t$ 的联合优化不等于严格 Score Centering；其最优解可实现性未解决。
- Doob 投影给出给定信息集的 oracle CV，不等于 Score baseline，也不等于精确 critic。
- clipped TIS 权重不是原始 IS 密度比；需保留 $Z=E_q[W]$ 的归一化因子。

## 3. 预实验目标

EXP-001 只验证有限动作、有限 Horizon 下的数学恒等式和构造性反例。它不验证新颖性，不验证真实 LLM 的跨 Token 相关强度，也不验证训练收益。

| ID | 内容 | 预期结果 |
|---|---|---|
| P0 | GPT 原始两 Token Bernoulli 反例 | 单步目标下降、完整方差上升；核对原始计算 |
| P1 | 逐 Token 刚性 | 满支撑动作基唯一恢复 $s-\bar s$ |
| P2 | $T=Bs+\lambda p$ 分解 | 满秩/降秩边界及矩阵参数非唯一性 |
| P3 | 二阶矩最优与方差最优 | 精确值不同，验证 $4/75$ 差额 |
| P4 | 跨 Token 条件协方差恒等式 | 精确恒等式、充分条件及非必要性反例 |
| P5a | On-policy XOR | 单步最优 $B=1/2$，完整方差最优 $B=0$ |
| P5b | 非零 TIM Bernoulli | 单步最优 $B=0.58$，完整方差最优 $B=0.16$ |

## 4. 预实验协议与验收

具体输入、解析值、执行顺序、精确算术要求见 `experiments/EXP-001/spec.md`。

执行约束：

- 仅 CPU；动作数不超过 3；$T\le3$；参数维度不超过 4。
- 使用 `fractions.Fraction` 或等价精确有理数；浮点仅作交叉检查。
- 任何解析值不一致立即停止，不得静默修改协议。
- 执行后归档 `run_manifest.json`、`metrics.csv`、`report.md`、`logs/`、`figures/`。
- 未经 Human 批准与 Protocol Freeze，Codex 不得执行。

## 5. 当前未解决的问题

1. Theorem R 的奖励类假设是否与目标应用中的可实现 Reward 类一致。
2. 聚合估计器的 gauge 分解在实际 rollout filtration 下有哪些可计算规范形式。
3. 一般鞅差控制变量类是否存在可实现的非平凡最优解，是否需要 critic 或模型条件矩。
4. 与 OTB 的精确跨 Token baseline、TrajCV、2610.04766 的 control-variate 投影之间，是否存在实质性理论增量。OTB 已讨论训练-采样差异，但其主线与实验范围不等同于强 staleness / quantization 下的通用 SC 变换。
5. T1–T2 测度修正与 Score Centering 的组合不在本轮预实验范围内。
6. DLC、GRACE、ABC 仍需全文审查后才能用于 novelty 判断。

## 6. 预实验停止标准

- P0–P5 任一精确结果与解析推导不一致：停止并返回理论修订。
- P1/P2 的秩或零空间结果与命题不符：停止，检查假设与参数化。
- P4 两侧不一致：停止，检查 filtration、可测性与条件分布。
- P5 反例不能复现方向反转：停止，撤回“局部目标与完整方差可反向”的对应构造。
- 全部通过只表示有限维数学检查通过，不表示研究 GAP 已成立或 LLM 方法有效。

## 7. 审批状态

**当前状态：READY_FOR_HUMAN_APPROVAL（等待 Human 批准）**。

Human 批准后，GPT 更新 Protocol Freeze 记录；Codex 才能实现并运行 CPU 精确枚举。完成后由 GPT 独立审查原始结果。未经结果审查，不进入 LLM 训练预实验。
