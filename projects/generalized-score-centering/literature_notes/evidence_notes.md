# Evidence Notes — 逐篇证据锚点

**用途**：记录 `idea.md` 与 `research_proposal.md` 中每一条文献结论的原文依据，供 GPT 独立复核（TASK-010）。
**方法**：仓库 `paper/` 下 14 篇 PDF 经 `pdftotext -layout` 提取为文本后分块精读；补充检索的 4 篇按证据等级标注。行号指提取文本的行号，页码因提取工具未保留，故以"章节/公式/定理编号"为锚。
**规则**：`abstract_only` 的文献**不用于任何 novelty 判断**，只用于风险提示。

证据等级：`full_text`（全文分块读完）/ `partial_text`（读指定部分）/ `abstract_only`（仅摘要）。

---

## A. 核心文献（14 篇，full_text）

### 01 Li et al., 2026 — The Optimal Token Baseline (arXiv:2602.07078)

- **题目/作者**：The Optimal Token Baseline: Variance Reduction for Long-Horizon LLM-RL；Yingru Li, Jiawei Xu, Ziniu Li, Jiacai Liu, Wei Liu, Yuxuan Tong, Longtao Zheng, Zhenghai Xue, Yaxiang Zhang 等。
- **阅读范围**：全文分块；重点 Appendix C。
- **本项目使用的结论**：
  1. 精确 token 级基线 $B_t^\star$ 含跨 token 项：Eq. (29) 给出 $B_t^\star$ 的精确表达式，Eq. (30) 给出 $B_t$；行 1004–1012。【已有】
  2. 可处理的单步形式依赖两个近似：Gradient Consistency，Eq. (31) $\langle s_k,s_t\rangle\approx\alpha_{k,t}\|s_k\|\|s_t\|$ 与 Eq. (32)；以及 Future Energy Homogeneity（Assumption C.2），配合 Eq. (33) $\mathbb E_\tau[(G_t-B_t)W_T]=0$、Eq. (34) 得到实用 $B_t^\star$；Proposition C.3（Convex Decomposition）给出 Assumption C.2 下全轨迹基线到因果基线的分解。行 1022–1089。【已有】
- **对本项目的含义**：奖励侧"精确解含跨项"不是新发现；本项目的差异必须落在**分数侧 + DF1 约束 + 鞅二分**，且写作时须逐式对照 Eq. (29)–(34)，说明我们的联合问题不是 OTB 的重新参数化。
- **限制**：本轮未复现其推导；Eq. (29)–(30) 的精确形式需在写作阶段逐式核对。

### 02 Liu, Bacon & Brunskill, 2019 — Curse of Horizon (arXiv:1910.06508)

- **题目**：Understanding the Curse of Horizon in Off-Policy Evaluation via Conditional Importance Sampling。
- **本项目使用的结论**：IS 的方差随 horizon 指数增长；条件 IS 是缓解手段。【已有】
- **用途**：仅用于说明"测度轴（IS/TIS）是一个独立且已拥挤的方向"，支撑 D2 的轴 2 划分。不涉及分数变换。

### 03 Greensmith, Bartlett & Baxter, 2001 — Variance Reduction Techniques (NeurIPS 2001)

- **题目**：Variance Reduction Techniques for Gradient Estimates in Reinforcement Learning。
- **本项目使用的结论**：最优状态相关基线 $b^\star(s)=\mathbb E[(\nabla_\theta\mu/\mu)^2R\mid s]/\mathbb E[(\nabla_\theta\mu/\mu)^2\mid s]$，Thm 4。【已有】
- **注意**：06 在引用时写的是 Greensmith et al. (2004, Theorem 11)——期刊版定理编号不同。写作引用时须统一版本并核对编号。
- **用途**：奖励侧 baseline 理论成熟度的证据（D2 轴 1 已被高度覆盖）。

### 04 Marek & Ryabinin, 2026 — Score Centering (arXiv:2609.20807)

- **题目**：Score Centering Stabilizes Off-Policy Reinforcement Learning。
- **本项目使用的结论**：
  1. 协方差恒等式：Eq. (3) $\mathbb E_q[Rs_y\mid\cdot]=\mathbb E_q[R]\bar s+\mathrm{Cov}_q(R,s_y)$。行 276–278。【已有】
  2. 中心化分数：Eq. (4) $\tilde s_y=s_y-\bar s$；Eq. (5) 中心化后的期望更新等于协方差（在 $q$ 下）。行 315–321。【已有】
  3. $p=q$ 时 SC 是 no-op（行 333）。【已有】
  4. top-k 近似：$k=128$；尾部模型 Eq. (7)；top-k 缩减 Eq. (8)；§4.1 与行 717–752、857–962。【已有】
  5. IS 组合：§A.2。【已有】
- **用途**：本文全部设定的出发点；Theorem R 的类定义直接来自 04 的 SC 形式（奖励无关、逐 token、对任意 $R$）。
- **限制**：04 未刻画合法变换类；未讨论中心化的方差最优性。

### 05 Bai, Ye, Zhang, Kumar & Zhang, 2026 — Regularized Score Centering (arXiv:2611.21791)

- **题目**：Regularized Score Centering。
- **本项目使用的结论**：
  1. Theorems C.1 与 C.2 给出正则化收敛保证；Theorem C.29 给出无正则比较。行 549–550、1446–1447。【已有】
  2. Proposition C.15：带权重的无偏条件中心；MC 中心（MC32/MC128/MC512）的样本界；使用 TIS 奖励权重。行 356、554、613、1313。【已有】
- **用途**：D2 轴 4（偏差预算/正则化）已被覆盖的证据；本项目不把 bias–variance 联合优化作为核心创新，正因 05 已占此位。
- **限制**：05 预设正则强度，不刻画可行集。

### 06 Han & Hu, 2026 — Baselines and Score Centering (arXiv:2610.22263)

- **题目**：Baselines and Score Centering in Policy Gradient Estimation。
- **本项目使用的结论**：
  1. **Prop. 5 / Eq. (17)**：$\frac{1}{n-1}\sum_i(X_i-\bar X)(Y_i-\beta)=\frac{1}{n-1}\sum_i(X_i-\alpha)(Y_i-\bar Y)=\hat\sigma_1$；"it suffices to center either $X$ or $Y$, and performing both has no further effect"。行 486–510。**这是与定理 F 最尖锐的撞车点**（见 idea.md §3.2 边界注记、§9.4 反驳 5）。【已有】
  2. Prop. 8：对任意常数 $b$，$\mathbb E\hat\sigma_{\mu_Y}(b)=\sigma_{XY}$；Prop. 9：两种估计量的方差比较（残差均值 $m=\mu_X-b$）；Prop. 10：RLOO 与 Dr. GRPO 是样本均值估计量；Prop. 11：组均值基线下的序列级中心化；Prop. 14：token 级估计量 $\sigma^{\mathrm{tok}}=\mathrm{Cov}_{\hat\pi}(R,D)$；Prop. 15：组均值基线的 token 级中心化。行 534–931。【已有】
  3. 最优奖励基线（Eq. 21 附近）：$b^\star=\mathbb E[X\|Y-\mu_Y\|^2]/\mathbb E\|Y-\mu_Y\|^2$（行 682 引用 Greensmith et al. 2004 Thm 11）。【已有】
- **用途**：D2 奖励侧覆盖的核心证据；论文背景明确讨论 training–inference mismatch 与 policy staleness，不能标注为“无 TIM”。Theorem F′ 的增量边界必须相对 Prop. 5–15 逐条界定。

### 07 Li et al., 2025 — Trust Region Masking (arXiv:2512.23075)

- **题目**：Trust Region Masking for Long-Horizon LLM Reinforcement Learning。
- **本项目使用的结论**：掩码/信任域处理长程 LLM RL 的方差与稳定性；属于训练稳定性工程，与分数变换理论无直接交集。【已有】
- **用途**：背景引用；D2 轴 2/4 的邻近工作。

### 08 Zhang, 2026 — Sequence-Level Score Centering (arXiv:2612.02448)

- **题目**：Sequence-Level Score Centering Stabilizes Off-Policy LLM Reinforcement Learning（Apple）。
- **本项目使用的结论**：
  1. Theorem 1：SeqSC 对任意策略、任意采样器、任意 mismatch 来源消除 rollout 和中的奖励无关漂移（行 744）。【已有】
  2. 前缀比率 $\prod_{u=1}^t r_u$ 在采样器下是均值一鞅（行 521、560）；可选停止（optional stopping）在 $M_t$ 越界时停止更新，保持精确性（行 480–486）。【已有】
  3. Proposition 2：(c) 闭式中心化（行 574、1381）；(g) 精确性并在 $a=0$ 时退化为 IS 加权的 token 级 SC（行 763、1553）。【已有】
  4. Corollary 1：带符号优势（signed advantages）下的处理（行 746）。【已有】
- **用途**：D1 中"$h$ 可以是整条序列"的证据；D4 中"停止改变鞅结构"的出发点。
- **限制**：08 证明序列级 SC 可行，但不刻画变换类，不优化跨 token 方差。

### 09 Cheng, Yan & Boots, 2019 — Trajectory-wise Control Variates (arXiv:1908.03263)

- **题目**：Trajectory-wise Control Variates for Variance Reduction in Policy Gradient Methods。
- **本项目使用的结论**：轨迹级控制变量分解；per-state baseline 之后仍留下时间（跨 token）耦合。【已有】
- **用途**：D4 的现象学证据（跨 token 耦合被触及但未在 TIM+SC 下处理）。

### 10 Papini, Manganini & Metelli, 2024 — Active Importance Sampling (RLJ/RLC 2024)

- **题目**：Policy Gradient with Active Importance Sampling。
- **本项目使用的结论**：主动选择行为策略以降低 IS 方差。属于测度轴。【已有】
- **用途**：D2 轴 2 覆盖证据；不同问题设定。

### 11 Wu et al., 2018 — Action-Dependent Factorized Baselines (ICLR 2018, arXiv:1803.07246)

- **题目**：Variance Reduction for Policy Gradient with Action-Dependent Factorized Baselines。
- **本项目使用的结论**：动作相关基线的一般形式与可行性条件。【已有】
- **用途**：D2 轴 1（奖励侧）覆盖证据；定理 F 特例表中"动作依赖 $\psi$"的文献对应。

### 12 Xie, Ma & Wang, 2019 — Marginalized Importance Sampling (NeurIPS 2019)

- **题目**：Towards Optimal Off-Policy Evaluation for Reinforcement Learning with Marginalized Importance Sampling。
- **本项目使用的结论**：边缘化 IS 用于 OPE，降低方差。【已有】
- **用途**：D2 轴 2 覆盖证据；不同问题设定（OPE 而非策略优化）。

### 13 Zhang et al., 2021 — Variance-Reduced Policy Gradient (NeurIPS 2021)

- **题目**：On the Convergence and Sample Efficiency of Variance-Reduced Policy Gradient Method。
- **本项目使用的结论**：方差缩减 PG 的收敛与样本效率分析。【已有】
- **用途**：D4 的背景（方差缩减在 PG 中的一般理论），不涉及 TIM/SC。

### 14 Hanna, Niekum & Stone, 2021 — Estimated Behavior Policy IS (Machine Learning 110:1267–1317)

- **题目**：Importance sampling in reinforcement learning with an estimated behavior policy。
- **DOI**：10.1007/s10994-020-05938-9。
- **本项目使用的结论**：估计行为策略对 IS 估计的影响。【已有】
- **用途**：D2 轴 5（估计误差）与轴 2（测度）的交叉证据；支撑"估计误差不是新问题"的判断。

---

## B. 补充文献（4 篇）

### 15 Zhao et al., 2026 — Variance-Optimal Control Variates (arXiv:2610.04766) — partial_text

- **题目**：Variance-Optimal Control Variates for Learning with Black-box Feedback；Zihao Zhao 等（3 位作者）。
- **阅读范围**：摘要、引言、问题设定、§4.1；定理编号 4.4/4.5 来自该部分阅读。
- **摘要核实的结论**（原文摘要）：
  1. 即使精确的 action-value 函数也可能**任意远离**方差最优；差距来源：value function 只最小化每个动作自身梯度项的噪声，而动作可通过**共享参数**影响估计器的其余部分。
  2. 一个简单的无偏修正（无额外 oracle 成本）可以把方差降低任意倍。
  3. 残差方差可以**按动作精确分解、无交叉项**（"decomposed exactly by actions with no cross terms"）。
  4. 该分解给出神经网络参数的闭式方差最小修正，可由一个简单投影计算。
- **用途与边界**：这是 D2/D4 最强的邻近工作。必须区分：其"无交叉项"是**按动作**分解（黑盒反馈设定），我们的跨项是**按 token**（自回归序列、TIM）。其修正作用于共享参数投影；我们的问题是 DF1 约束下的鞅差子空间优化。
- **限制**：未读全文；Theorem 4.4/4.5 的精确陈述需在写作前核对。

### 16 Li et al., 2026 — DLC (arXiv:2610.40945) — abstract_only

- **题目**：On the Origin and Evolution of Training-Inference Mismatch in LLM Reinforcement Learning；Yu Li 等（3 位作者）。
- **摘要核实的结论**：
  1. TIM 有两个来源：引擎数值差异与异步采样的陈旧权重；对一种来源有效的校正可能在另一种下失效。
  2. 在采样器权重处评估 trainer，可把每个采样 token 的误差精确拆为 numerical discrepancy 与 policy lag。
  3. numerical discrepancy 近似恒定，导致近似固定的偏差；**在每个前缀处对分数做中心化可移除其主导偏差**。
  4. policy lag 形成反馈回路；重要性加权只有在 lag ratio 集中时才有效；Qwen3-1.7B 上当比率的 ESS 低于 1/2 时失效。
  5. DLC = 中心化 numerical discrepancy + 对采样器权重裁剪 lag ratio + ESS<1/2 时重同步；Qwen3-0.6B/1.7B 上 KL 保持在两次独立 on-policy 训练的 2 倍以内。
- **用途**：**风险提示**——TIM 校正空间已有以"前缀中心化"为核心的方法。不用于 novelty 判断。
- **行动项**：写作前必须精读全文（TASK-010）。

### 17 Li et al., 2026 — GRACE (arXiv:2612.02058) — abstract_only

- **题目**：Refresh or Reweight? Two Kinds of Training-Inference Mismatch in LLM Reinforcement Learning；Runguo Li 等（3 位作者）。
- **摘要核实的结论**：
  1. 现有校正各自修复一个失败并暴露另一个：截断 IS 在量化 rollout 下减慢学习；**score centering 在训练后期使策略过度尖锐（over-sharpens）**；lag 上的信任域需要第二次前向。
  2. 这些失败是单一偏差分解中未受控的项；mismatch 分两类：lag（权重刷新可移除）与 engine discrepancy（刷新后仍存在）。
  3. 有界重要性权重下，偏差下限由 **leak**（trainer 在权重上限之上的概率质量）决定；leak 在刷新时的值与之后的增长可从 top-K log-prob 在线区分两类。
  4. GRACE = 每次更新中心化 + lag 部分超预算时刷新 + discrepancy 增长时启用截断；九种设定（stale/quantized/async FP8/NVFP4，Qwen3 至 8B）中均取得最高精度。
- **用途**：**风险提示**——"SC 在 TIM 下会 over-sharpen"是对 SC 的直接批评，与本项目"SC 的目标是 T2 而非 T1"的分析可能相关（T2 偏差的后果之一）。不用于 novelty 判断。
- **行动项**：写作前必须精读全文。

### 18 Pan et al., 2026 — ABC (arXiv:2609.36058) — abstract_only

- **题目**：ABC: Advantage-Based Control Variates for Reinforcement Learning with Verifiable Rewards；Hsiao-Ru Pan 等（3 位作者）。
- **摘要核实的结论**：
  1. RLVR 背景下，critic-free 方法（GRPO）有效；actor-critic 的价值函数近似误差会通过 TD 误差等优势估计引入偏差。
  2. 以 advantage-value 形式重访轨迹级控制变量（ABC）；其**协方差结构与 DAE 的 return decomposition 密切相关**。
  3. ABC 与 DAE 结合为单一 actor-critic 算法；offline-to-online RLVR；数学推理任务上以更少在线步数与 GRPO 竞争。
- **用途**：**非 TIM 论文**。奖励侧轨迹级 CV 的撞车风险；其"协方差结构 ↔ return decomposition"与我们的 Theorem F/跨项公式可能相邻，需在写作前核对。
- **行动项**：写作前读全文（至少读其协方差结构部分）。

---

## C. 主张 → 证据锚点总表

| idea.md 中的主张 | 依据 | 位置 |
|---|---|---|
| SC 估计量的期望是采样器下的协方差 | 04 Eq. (3)–(5) | A-04 |
| $p=q$ 时 SC 为 no-op | 04 行 333 | A-04 |
| top-k 中心化的精度/成本 | 04 Eq. (7)–(8)、§4.1 | A-04 |
| 序列级 SC 精确消除漂移 | 08 Thm 1 | A-08 |
| 可选停止保持精确性 | 08 §3、Prop. 2(g) | A-08 |
| 最优状态基线公式 | 03 Thm 4；06 Eq. (21) 附近 | A-03、A-06 |
| 中心化奖励或分数等价 | 06 Prop. 5 / Eq. (17) | A-06 |
| token 级估计量 = $\mathrm{Cov}_{\hat\pi}(R,D)$ | 06 Prop. 14 | A-06 |
| RLOO/Dr. GRPO = 样本均值 SC | 06 Prop. 10/11 | A-06 |
| 精确 token 基线含跨 token 项 | 01 App. C Eq. (29)–(30) | A-01 |
| 单步近似依赖两个假设 | 01 Eq. (31)–(34)、Assumption C.2 | A-01 |
| 正则化 SC 的收敛保证 | 05 Thm C.1/C.2 | A-05 |
| per-state baseline 后仍留时间耦合 | 09 全文 | A-09 |
| 精确 value function 可任意远离方差最优 | 15 摘要 + §4.1 | B-15 |
| 前缀中心化移除 numerical discrepancy 的主导偏差 | 16 摘要 | B-16 |
| SC 在 TIM 下后期 over-sharpen | 17 摘要 | B-17 |

## D. 未核实事项（GPT 复核清单）

1. **06 Prop. 5–15 与定理 F 的增量边界**：逐条确定哪些是我们的增量、哪些是重述（最高优先级）。
2. **01 Eq. (29)–(34) 的精确形式**：逐式对照，确认"DF1 + 分数侧"的联合问题不是 OTB 的重新参数化。
3. **15（2610.04766）全文**：特别是 Thm 4.4/4.5 的精确陈述，以及"no cross terms"的确切含义（按动作 vs 按时间）。
4. **16/17/18 全文**：TIM 校正与奖励侧 CV 的撞车风险。
5. **Greensmith 版本差异**：2001 NeurIPS 版 Thm 4 vs 2004 期刊版 Thm 11，引用时统一。
6. **08 的权重形式**：SeqSC 的中心化项 $c_t=\mathbb E_q[W_t s_t\mid h_t]$ 与我们的 $s-\bar s$ 在 $W_t\equiv 1$ 时的对应关系，写作时需精确表述。


## E. GPT 独立审查补充（2026-12-10）

1. **06 Han & Hu 不应标为无 TIM**：其摘要与背景明确将 training–inference mismatch / policy staleness 作为 off-policy policy-gradient 估计的动机。它仍未给出本项目所需的一般 score-transform admissible-class 分类。
2. **V1.1 数学修订仍有错误**：聚合刚性证明、Doob 投影与 baseline 的关系、动作依赖乘法的 DF1 条件、P5a 轨迹值和 P5b 单步目标均需按 `idea.md` V1.2 修订。
3. **补充文献 15–18 的证据等级不变**：15 为 partial_text；16–18 为 abstract_only。不得用于 novelty 的确定性判断，需 GPT 后续全文审查。
4. **TIS 混合测度**：clipped weight 通常不是归一化 RN 导数；任何使用 clipped weight 的期望分解都必须保留归一化常数 $Z=E_q[W]$。
