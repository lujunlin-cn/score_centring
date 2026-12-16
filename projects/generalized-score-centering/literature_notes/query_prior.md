# 路线一的查询下界与最接近的先例

2026-12-16 · TASK-044 · GPT-6 Codex 独立文献审计。研究者已选择路线一。本次对照[单路径及均匀前缀的候选定理](../experiments/EXP-002/v1.1/review/original_claims.md)、[固定日志的更新恢复](../experiments/EXP-002/v1.1/review/center_budget.md)、[揭示采中概率的固定日志模型](../experiments/EXP-002/v1.2/query_math_review.md)、[允许点名查询的局部问题](../experiments/EXP-002/v1.2/access_review.md)与[非均匀前缀稿](../experiments/EXP-002/v1.2/nonuniform.md)。证据取自所列原文，实验结论按原文表述。

**判断。** 仅靠均匀前缀的碰撞率、辅助动作无偏和头尾分层，ICML 创新证据不足。最值得独立复审的是非均匀前缀下的联合上下界。其可取之处在于上界只读已访问的精确到达概率和尾质量，下界即使允许全表到达信息、采中概率、自适应查询仍成立。若这一结果经得住反例审查，且能说明对应的日志条件在哪类真实系统中成立，路线一可形成 ICML Theory 的候选主张。ICML 2027 的 Theory 说明允许自足理论独立成立，也允许审稿人要求有助于解释主张的适度验证。[ICML 2027 贡献类型，Theory 与 Requests for Additional Evidence](https://icml.cc/Conferences/2027/ContributionTypes)

| 主张 | 先例与适用范围 | 仍需检验的增量 |
| --- | --- | --- |
| 普通离散协变量下的条件协方差估计与 $J/N^2$ 碰撞代价 | 直接估计器与证明先例，见 §1 | 采中真实概率、头部信息和查询预算加入后，原困难分布能否继续隐藏目标 |
| 独立辅助动作及头尾分层降低中心估计噪声 | 已有理论公式和工程实现，见 §2 | 对精确概率接口和有限辅助预算证明信息下界，区分有偏和无偏规则 |
| 日志给出采中概率、选择条件集合后采样 | 已有标准观测模型，见 §3 | 仅允许在已访问节点请求固定集合，无额外奖励，目标是总体 T2 |
| 固定组内合并前缀、逆样本数方差和平方根分配 | 经典分层与条件均值估计，见 §4 | 只回传编号、回传准确概率以及返回完整分布的最优风险可有实质差别 |
| 非均匀被动样本、未知尾律与同前缀查询 | 被动部分的凸规划已有相近形式，见 §5 | 交互信息下界、无需完整目录的分配、相同重复概率下风险阶分离 |

## 1. 最强碰撞先例可以直接推到条件协方差

Zeng、Balakrishnan、Han 与 Kennedy 的 *Causal inference with high-dimensional discrete covariates* 以 $X$ 表示类别、$A$ 表示二值处理、$Y$ 表示结果。本项目关注期望条件协方差 $\eta=E[\operatorname{Cov}(A,Y\mid X)]$，即其 §5.2 的加权处理效应分子。该节第 15 页式 (15) 直接给出二阶校正核，第 16 页定理 6–7 和第 61–64 页附录 C.10–C.11 说明在已知类别概率时可得 $O(1/N+J/N^2)$ 风险上界。将两项回归函数设零，核即

$$
\widehat\eta=\frac1N\sum_i A_iY_i-
\frac1{N(N-1)}\sum_{i\ne j}\frac{\mathbf1\{X_i=X_j\}A_iY_j}{p_{X_i}}.
$$

在本项目将一个变量换成尾部指示乘有界分数，另一个换成奖励，再把已知头部均值算回。单个匹配核二阶矩的额外 $\tau$ 因子来自尾部事件概率。核和配对思想已经存在。[Zeng 等 arXiv 2405.00118v3 第 15–16 页](https://arxiv.org/pdf/2405.00118v3#page=15) · [附录 C.10–C.11](https://arxiv.org/pdf/2405.00118v3#page=61)

**定理 4 的下界比标题显示的更近。** 第 13 页定理 4 书面目标为同质处理效应。第 55–58 页附录 C.8 的子族可以直接用于 $\eta$。将原文的扰动参数改记为 $\lambda$，每类等概率，零假设中处理倾向和两类结果均值皆为 $1/2$。备择中 $\xi_j$ 是独立公平符号，$r^2=\lambda/8$，处理倾向为 $1/2+r\xi_j$，两类结果均值分别为 $1/2-r\xi_j\pm\lambda/4$。原文对每类混合后单条的观测律一致，泊松化样本量下卡方散度受 $\exp(CN^2\lambda^2/J)-1$ 控制。[定理 4](https://arxiv.org/pdf/2405.00118v3#page=13) · [原构造与散度界](https://arxiv.org/pdf/2405.00118v3#page=55)

**独立推论。** 二值处理下的条件协方差为处理倾向乘其补数再乘条件效应。因此每张备择表都给出 $\eta=(1/4-\lambda/8)\lambda/2$，零假设为 0，差距与 $\lambda$ 同阶。固定样本量 $N$ 也可直接算。将每类四单元备择概率写作 $(1/4,\dots,1/4)+\xi_j\Delta$，由第 56 页 $\|\Delta\|_2^2\le C\lambda$。设 $P_1$ 是对整张表混合后的样本律，$P_0$ 是零假设样本律。将两份独立符号向量的似然比相乘，对零假设积分得

$$
1+\chi^2(P_1\|P_0)
=E_{\xi,\xi'}\left(1+\frac{4\|\Delta\|_2^2}{J}\sum_j\xi_j\xi_j'\right)^N
\le\cosh\left(\frac{4N\|\Delta\|_2^2}{J}\right)^J
\le\exp(CN^2\lambda^2/J).
$$

后两步用 $1+t\le e^t$ 和 $\cosh(t)\le e^{t^2/2}$。取 $\lambda$ 为足够小常数乘 $\min(1,\sqrt J/N)$，二元检验即给普通观测下 $\min(1,J/N^2)$ 的均方下界。固定 $\tau$、无查询时，仅看到这种量级不足以支撑新颖性。

**为什么额外信息需要新证明。** 如果在该二值处理模型额外给出实际采中处理的精确概率，单次观察就能算出处理倾向，两假设下分别为 $1/2$ 和 $1/2\pm r$。即便直接把四个 $(A,Y)$ 单元编码成一个动作，该构造中各单元质量也从 $1/4$ 偏移，精确概率同样会暴露假设。本项目的四动作困难族使单条记录只揭示两个标记中的一个。只有同节点的头、尾信息合并时，才暴露与先验方向相关的乘积符号。该性质在回传概率后仍成立。[非均匀稿 §5.2–5.3](../experiments/EXP-002/v1.2/nonuniform.md)

## 2. Score Centering 的原文已覆盖哪些观测

- **原始 SC。** Marek 与 Ryabinin 第 6 页 §4.1、附录 A.1–A.3 第 12–14 页式 (7)–(12) 用真实头部和训练器尾比例复原近似分布，同时保留实际采中 token 的真实日志概率。第 14 页 §A.4 与第 15 页图 5 的消融比较 top-32、128 和全词表。作者在其配置观察到相近训练准确率，其中大模型有单种子曲线。该证据要求说明为什么项目考虑的尾部困难配置在真实模型上值得研究。[原始 SC §4.1](../references/papers/marek_2026_score_centering.pdf#page=6) · [附录 A](../references/papers/marek_2026_score_centering.pdf#page=12)
- **SeqSC 与 RSC。** Zhang 的 SeqSC 第 23 页式 (14)–(15) 还分析了建模尾部对归一量的影响。Bai 等的 RSC 第 11–12 页 §5.2、图 4 已用同前缀有放回独立动作替代建模尾部，第 28 页式 (C.13) 固定辅助样本数。第 39–42 页命题 C.14–C.15 和式 (C.36)–(C.41) 给组均值校正和方差上界。特别是第 41 页命题 C.15 的证明已经指出，条件于回答、对独立辅助动作求均值可恢复精确中心更新。第 50 页引理 C.27 的 $1+1/M$ 对应策略比较核的二阶矩。该文未给本稿的被动配对与自适应查询联合下界。[SeqSC 附录 B.2](../references/papers/zhang_2026_sequence_level.pdf#page=23) · [RSC §5.2](../references/papers/bai_2026_regularized.pdf#page=11) · [命题 C.15 的证明](../references/papers/bai_2026_regularized.pdf#page=41) · [引理 C.27](../references/papers/bai_2026_regularized.pdf#page=50)
- **尾部分层。** Liu 等在离散随机梯度中把头部精确和与条件尾样本结合，第 2–3 页式 (8)、(16)、(19)–(21) 已给尾质量平方乘尾内方差及与固定预算 minibatch 的比较。Yihua Zhang 技术文章 §3.5 式 (117)–(122) 在 SC 中给出同类实现。Tian 的公开研究笔记第 43–44 页式 (44)、第 58 页附录 A.14 直接给单前缀附加方差 $E[A^2]\operatorname{tr}\Sigma/K$，精确头部情形将 $\Sigma$ 换为尾质量平方乘尾内协方差。第 18 页明确限定方差分析在单前缀。后两项为公开技术资料。[Liu 等 ICML 2019](https://proceedings.mlr.press/v97/liu19c/liu19c.pdf#page=2) · [Zhang §3.5](https://normaluhr.github.io/en/p/score-function-centering/) · [Tian 式 (44)](../references/papers/tian_2026_error_analysis.pdf#page=44)
- **能重放完整采样器时。** Aghajohari 等第 4–5 页 §3.1 给出采样器 logits 重放与 SC 的梯度对应，第 11–12 页讨论梯度对齐和隐藏状态传输。若额外调用本来就要重算全词表 logits，必须将直接精确求和与单独抽取动作按同一系统成本比较。条件样本个数的改进不能折算成固定比例的训练加速。[Sampler Replay §3.1](../references/papers/aghajohari_2026_sampler_replay.pdf#page=4) · [§5–6](../references/papers/aghajohari_2026_sampler_replay.pdf#page=11)

## 3. 采中概率与条件查询已有标准模型

**采中编号及其真实概率。** Onak 与 Sun 在 AISTATS 2018 的 *Probability–Revealing Samples* 第 1–2 页定义 PR 样本，并允许特定相对误差。第 7–8 页算法 3 及引理 6.1 对两个未知分布各取 $k$ 个样本，使用同标签匹配估计两分布的全变差距离。精确概率下把原文 $\operatorname{Var}(T)\le k^2n+2k^3$ 除以 $k^4$ 即得 $n/k^2+2/k$，其中 $n$ 是字母数。第 8 页引理 6.2 给出相等性检测的样本下界，要求 $\epsilon<1/100$ 且 $n=\omega((1/\epsilon)^{10})$。该条的书面结论限于其检测问题与参数范围。这里已有强观测和同标签配对的组合。仍需单独处理多条带奖励的主路径、仅回传动作和概率的若干辅助请求、奖励与分数的条件协方差，以及各前缀质量不同的情况。[定义与主要结果](https://proceedings.mlr.press/v84/onak18a/onak18a.pdf#page=1) · [算法 3 和引理 6.1–6.2](https://proceedings.mlr.press/v84/onak18a/onak18a.pdf#page=7)

**任选集合后抽取。** Chakraborty、Kumar 与 Meel 在 MFCS 2023 的 *Support Size Estimation: The Power of Conditioning* 第 33:7 页定义 5–6 给出 COND-PR 与 COND-EVAL。前者允许任意非空质量集合 $S$，按条件律返回编号与原始概率，后者还返回条件概率。第 33:5–6 页定理 1–2 针对支持大小估计。已知 $S$ 的总质量时，两类概率可互换。项目中允许的集合限于已访问前缀处的全动作集或一块预先固定的尾部。若能逐次任意排除已发现动作、直接指定单个动作求概率，或为新分支请求奖励，应重新定义可识别性和下界。[定理 1–2 与定义 5–6](https://drops.dagstuhl.de/storage/00lipics/lipics-vol272-mfcs2023/LIPIcs.MFCS.2023.33/LIPIcs.MFCS.2023.33.pdf#page=5)

## 4. 给定整组主日志，哪些分配与下界已经存在

**只回传动作时的分配。** [固定日志稿](../experiments/EXP-002/v1.1/review/center_budget.md) 先合并同题同前缀的系数，再按每组方差系数 $v_h$ 最小化 $\sum_h v_h/n_h$。连续解按 $\sqrt{v_h}$ 分配，在每组已有一次抽样的整数情形按 $v_h/[n_h(n_h+1)]$ 分配下一次。Wright 的美国人口普查局工作论文正文第 3–5 页式 (4)、(7)–(12) 与 Algorithm I 已给经典 Neyman 分配和整数规则。其有限总体校正中与 $n_h$ 无关的常数不影响最优分配。[Wright，2014](https://www.census.gov/content/dam/Census/library/working-papers/2014/adrm/rrs2014-07.pdf#page=5)

**重复使用同一条件律。** Bourigault 等 *Tail-Influence Sampling for CVaR Policy Evaluation* 第 3–6 页 §3、式 (4)–(8) 与定理 1–3 先合并某一条件核在多处使用的影响，再算方差、做平方根分配和先导估计，给出固定维度与正间隔条件下的渐近效率。其 tail 指回报分布的低端，SC 这里的尾部指头部集合外的动作。两者共享的原则是同一抽样结果在多处使用时应先合并影响。[Bourigault 等，2609.38096v1](https://arxiv.org/pdf/2609.38096v1#page=4)

**按出现过的不同动作做逆纳入加权。** [精确回传稿 §2.1](../experiments/EXP-002/v1.2/query_math_review.md) 对固定 $n$、每次命中概率 $\rho$ 的抽样，用 $a_i=1-(1-\rho p_i)^n$ 给出已见项的纳入概率，式 (2) 即基于已知中心的 Horvitz–Thompson 估计。此处的特殊性是设计由未知律决定，回传 $p_i$ 后只计算已入样动作的 $a_i$ 已足够。任给分数表中最大若干离差平方和 $T(n)$ 的上下界、头部排序导致的可行概率上限、无偏和可偏规则之间的差距，需要另外分析。

**无偏下界已有同一证明。** Aronow 与 Lopatto 的 *Minimax unbiased estimation for finite populations with bounded outcomes* 第 3–4 页定理 1–3 在固定抽样设计下给出有限总体无偏估计风险下界 $\sum_i r_i^2(1/\pi_i-1)$，其中 $r_i$ 是各结果区间半径，$\pi_i$ 是纳入概率。第 5–6 页把结果置于区间两端，用独立符号乘纳入指示构造正交变量，再用 Bessel 不等式。与本稿式 (10) 的标量、抽样设计独立于结果的情形同构。原文还在期望纳入数约束下给出按半径截断的最优概率。固定日志稿中的新增证明责任是给定完整自适应历史后仍使未命中的配对符号独立、用期望访问数控制命中概率，并在逐次实现都不超过 $B$ 次调用的限制下得到与固定向量表几何适配的上界。原文第 2–3 页已给具有已知中点的逆纳入估计。[Aronow 与 Lopatto，2605.20572v1，定理 1–3](https://arxiv.org/pdf/2605.20572v1#page=3) · [定理 1 证明](https://arxiv.org/pdf/2605.20572v1#page=5)

### 4.1 允许点名查询时的相邻问题

Canonne 与 Rubinfeld 第 2 页定义 1 已把随机样本 SAMP 和点名求概率 EVAL 合称为双重访问。若把查询成本合计，则每个 PR 可由一次 SAMP 和一次 EVAL 实现。若两类服务各有独立硬上限，就需要分别核算。Price 等的 *Total Variation Distance Estimation in Autoregressive Models* 第 7–8 页定义 1–3 还允许任选前缀，分别给出整行条件律、单个样本或带相对方差约束的无偏行估计。该文的目标是两个自回归分布的全变差距离。已访问前缀处只给一条动作的精确概率，与其整行接口可区分的信息不同。[Canonne 与 Rubinfeld，1402.3835v1](https://arxiv.org/pdf/1402.3835v1#page=2) · [Price 等，2607.19510v2](https://arxiv.org/pdf/2607.19510v2#page=7)

[局部精确查询稿 §2 式 (3)](../experiments/EXP-002/v1.2/access_review.md) 使用 $n$ 个真实分布 $q$ 的 PR 样本和从已知分布 $r$ 产生的 $k$ 个点名查询。对残余被积函数 $(q_i-\gamma r_i)s_i$ 用固定数量的两组混合重要性抽样，再补回已知 $\gamma\mu_r$，就得到该稿的分母 $nq_i+kr_i$ 和完整估计式。He 与 Owen 第 4 页讨论带控制变量的估计，第 8–9 页 §3.2 式 (10)–(11) 给出平衡权重和固定分层混合抽样的等价关系。应优先审核给定均匀代理的全变差邻域、分别限制 PR 和 EVAL 次数时，无偏与可偏风险能否同时匹配两类困难分布。该稿的大支持假设与两类硬预算都影响结论。[He 与 Owen，1411.3954v1，第 4 页](https://arxiv.org/pdf/1411.3954v1#page=4) · [§3.2](https://arxiv.org/pdf/1411.3954v1#page=8)

## 5. 非均匀前缀的优化与既有离策略评价的重叠

Ma、Zhu、Jiao 与 Wainwright 在 *Minimax Off-Policy Evaluation for Multi-Armed Bandits* 第 7–9 页式 (8)–(10)、命题 2、定理 1 中，把未知奖励的目标策略价值估计转化为有偏差和抽样方差的选择。其式 (10) 的目标为

$$
\min_v\sqrt{\sum_h\frac{(\pi_t(h)-v_h)^2}{8n\pi_b(h)}}+
\frac12\sum_h|v_h|.
$$

最优点可取 $0\le v_h\le\pi_t(h)$，逐坐标截断不增两项。[Ma 等，2101.07781v1](https://arxiv.org/pdf/2101.07781v1#page=7)

**与本稿的代数对应。** 取[非均匀前缀稿式 (1)](../experiments/EXP-002/v1.2/nonuniform.md) 中所有正尾质量的节点，令 $W=\sum_h w_h>0$、$D=\sum_h d_h$、$\pi_t=w/W$、$\pi_b=d/D$、$n=D$、$v=z/W$。将上式平方再乘 $W^2$，因两个非负数的和的平方与各自平方的和只差至多二倍，得到与

$$
\min_{0\le x\le w}
\left\{\sum_h x_h^2/d_h+\left(\sum_h(w_h-x_h)\right)^2\right\}
$$

同阶的量。这正是辅助预算 $B=0$ 时的优化。更一般地，若所有节点的命中率相同为 $\ell>0$，固定 $x$、令 $L=\sum_h(w_h-x_h)$，对 $Y=\sum_h y_h$ 求 $\min_{0\le Y\le L}Y^2/(\ell B)+(L-Y)^2$，结果为 $L^2/(1+\ell B)$。此时只是残余项重标度。这里 $D$ 可为非整数，且一条主日志被多对共享。原文中的 $n$ 个独立回报样本不能从这些匹配对直接获得，所以此处只比较目标的形式。

**仍有实质差别的三点。**

1. 在 $q_h(A)$ 和头部概率都可见时，每个单条记录仍只能识别一类隐藏标记。配对才可能识别标记关系。自适应查询额外贡献的 KL 用 $B\max_h\ell_h\beta_h^2$ 控制，允许策略利用此前所有行动。该结论须在生成主日志前选定同一组参数。
2. 对不同 $\ell_h$，最优解在被动配对、辅助查询、允许偏差间按节点分配。只在访问到某个节点后才给出 $p_h,\tau_h$，仍可用两个经验阈值达到与提前拥有完整表相同的风险阶。证明须控制这两个随机阈值及未访问节点所占总质量。
3. 即便固定前缀数与碰撞概率 $\sum_h p_h^2$，相同尾质量下仍有 $\Theta(1/N)$ 和 $\Theta(1)$ 的两种最坏风险。该例说明仅靠一个重复率做预算判断会错阶。其作用是解释非均匀理论的必要性。

## 6. 对路线一的判断与检索边界

**主张选择。** 若目标是总体 T2，在明确定义的单位置模型下，[非均匀稿](../experiments/EXP-002/v1.2/nonuniform.md) 同时给出可访问的上界和带精确概率的交互下界。若目标是已生成的一组回答的全参数更新，则[固定日志稿](../experiments/EXP-002/v1.2/query_math_review.md) 中按分数表离差和剩余支持控制的风险更贴近应用。若实际系统允许点名求概率，则[两类查询稿](../experiments/EXP-002/v1.2/access_review.md) 更贴近相应接口。三类目标及其数据生成过程应分别陈述。单位置总体风险、逐组无偏恢复和训练收益之间都需要额外论证。

**可能削弱理论价值的条件。** 最坏有界表的 $\min(1/n,M/n^2)$ 在 $n\ll M$ 时保留普通均值的阶。非均匀稿假设每个已访问前缀都有精确到达概率，且同一题有 $N$ 条独立路径。其 §4.3 给出全律辅助抽样时确定性舍入的附加误差上界，要求头部编号准确、记录值是前缀的固定函数。若可直接重放完整支持、只能提前预取候选，或已知验证器可以随时生成新奖励，就要按实际观测重审。总体稿的 $1/N$ 匹配下界还要求低频质量有固定下界或奖励含独立未观测随机性。现有归档能验证的范围见[反方审查](../experiments/EXP-002/v1.2/objections.md)。

**检索范围。** 截至 2026-12-16，核到本文所列原文及项目已有 PDF。外部检索覆盖 expected conditional covariance、high-dimensional discrete covariates、probability-revealing samples、conditional sampling、dual access、finite population minimax unbiased estimation、multiple importance sampling、minimax off-policy evaluation 与 score centering。检索以定理、附录困难族和公开实现为线索。所核材料已有直接先例和等价优化，尚未定位到覆盖这几种观测条件的完整联合定理。这一结论限于上述检索，需继续核对相关更新及未索引稿件。参考链接锚定本次使用的版本或公开页面。数学推论由本次对照给出，外部论文没有为本项目的实验或工程收益作验证。
