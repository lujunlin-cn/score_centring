# restricted-recovery v1.4/v1.5 优先权审查

**审查用途**  ICML Theory pre-writing 查重，审查对象是 `EXP-002/v1.4/theory/identification.md`、`objections.md`、`robustness.md` 与 `EXP-002/v1.5/theory/interface_definition.md`、`packet_boundary.md`、`packet_boundary_formal.md`。本文件只记录文献证据、原文锚点和由这些文献支持的优先权判断。它不批准论文主张，也不替代 GPT Result Audit 或 Claude Research Audit。

**检索日期** 2026-12-19。原文优先使用项目已归档 PDF。页码同时给出 PDF 页和原刊页时，以 PDF 页作为本地复核定位。

## 结论摘要

1. **受限接口中的条件均值不是首创。** Basu 1958 已在有放回、不等概率抽样中记录被抽单位、编号及抽中概率，并在式 (7.1)--(7.3) 给出给定观测后的条件估计。项目 C23 的新颖性不能写成“首次条件化”或“首次 Rao--Blackwell 化”。
2. **条件重抽和分层重抽已有直接算法先例。** Douc、Cappé、Moulines 已证明分层重抽的条件方差不高于多项重抽，并给出系统重抽反例。Finke 等 2026 已给出固定祖先插入指定层的 conditional stratified resampling。项目的可辩护增量是把正计数条件律、固定 96 bit 可逆消息和梯度审计放在同一个接口内。
3. **固定长度枚举编码不是首创。** Cover 1973 的枚举编码给出类型集合的排名和逆过程。Babu、Kumar、Vatedka 2025 已给出无偏有限比特量化、type 抽样和枚举编码。项目可以主张特定词表、六抽、支持/计数联合状态的容量证书，不能主张“首次固定字长无偏量化”。
4. **逐支持无偏不能从 sampled-label 访问限制自动推出。** Onak--Sun 的 probability-revealing sample 已建立“标签 + 该标签概率”的观测原语。Canonne--Rubinfeld 明确区分 SAMP 与任意 EVAL。若允许绝对命中概率、时钟、共享随机或可变码表，v1.4 的容量和无偏下界需要重做。
5. **v1.5 的跨随机支持 UMVU 结论有一般统计学工具，但项目五块分类仍是项目推导。** Pinelis 的有限样本 UMVUE 判据和 Kagan--Malinovsky 的线性子空间分块理论可以作为证明框架。当前没有查到“六抽、24 层、两个独立随机支持包恰无全域 UMVU”的同题定理。该结论必须标成项目特例，不能把一般 UMVU 文献当作该具体结论的先例。
6. **SC 近邻已覆盖独立辅助中心和采样耦合。** Marek--Ryabinin 2026 以完整词表期望分数定义 SC。Bai 等 2026、Zhang 2026 已证明固定行为策略下独立辅助动作的条件无偏中心。Liu 2026 还分析 circular stratification，并指出与主样本耦合会放大某些坐标方差。项目应把创新点限制为“固定主轨迹、被动 sampled-label、原计数可逆、有限消息预算下的条件计数/梯度风险边界”。

## 原文对照表

| 项目主张或风险 | 直接原文证据 | 对项目的影响 | 可保留的论文表述 | 需要补入 BibTeX |
|---|---|---|---|---|
| 有放回抽样，给定命中单位和附带概率后取条件均值 | **D. Basu, On Sampling With and Without Replacement**, Sankhyā 20 (1958), journal pp.289--294。项目 PDF `basu_1958_sampling_replacement.pdf`，PDF p.6--7 对应 §7、journal p.292。式 (7.1) 定义普通观测均值，式 (7.2) 写出 `g*=E(g|T)`，式 (7.3) 给出给定不同单位及其抽中概率后的系数。原文还给出 `n=3,v=2` 的系数例子。ISI 记录 `https://dspace.isical.ac.in/items/d63bb899-ee18-4d87-b586-6f4951eac094`。重印 DOI `10.1007/978-1-4419-5825-9_17`。 | C23 的“观察支持、概率比例、条件计数均值”直接落入经典条件估计框架。Basu 不是相同编码接口，但足以否定条件均值本身的首创性。 | “在 sampled-label 受限接口下，我们把 Basu 型条件均值与可逆固定字长载荷结合，并分析其梯度风险。” | Basu 1958 原刊和重印 DOI |
| 无序标签/去重后的 Rao--Blackwell 梯度估计 | **W. Kool, H. van Hoof, M. Welling, Estimating Gradients for Discrete Random Variables by Sampling Without Replacement**, ICLR 2020，arXiv:2002.06043v1。项目 PDF p.4 Theorem 1，p.5--7 Theorems 2--3，明确无序 set estimator 是 Rao--Blackwell 化并保持无偏。OpenReview `https://openreview.net/forum?id=rklEj2EFvB`。 | 去序、重复消除和梯度方差降低均有先例。项目仍可研究有放回原计数保留和固定消息约束。 | “与无放回 Rao--Blackwell 梯度估计不同，我们保留原始有放回计数，并在 sampled-label 接口内做条件重抽。” | ICLR 2020 / arXiv 2002.06043 |
| 分层抽样降低条件方差，系统耦合可能变差 | **R. Douc, O. Cappé, E. Moulines, Comparison of Resampling Schemes for Particle Filtering**, arXiv:cs/0507025v1。项目 PDF p.5--6 §3.3--3.4。§3.3 由 Jensen 得 stratified conditional variance 不高于 multinomial。§3.4 给出 systematic resampling 的交错二点反例，方差可大于 multinomial。 | 项目独立层、循环平移和共享偏移的方差对照属于已有 resampling 设计谱系。共享随机不能静默当作独立层。 | “独立分层和循环平移是既有 resampling 结构的特定实例，本文比较其在可逆计数载荷中的风险。” | arXiv:cs/0507025v1 |
| 条件分层重抽可把指定祖先插入某层 | **A. Finke et al., Resampling in conditional SMC algorithms**, arXiv:2606.25603v1。PDF p.13 Algorithm 5 stratified resampling，p.14 Algorithm 6 conditional stratified resampling。Algorithm 6 先按 `vol(I_m(a))/(M W^a)` 选指定祖先所在层，再在该层条件抽样，其余层独立抽样。PDF p.37 Algorithm 31 讨论 random cyclical shift。 | 项目的“把原始计数作为指定祖先插入 24 层”有直接算法先例。Finke 的祖先是 SMC 粒子，项目原子是支持内正计数，接口和编码仍不同。 | “我们采用 conditional-stratified 的插入模式，把它专门化到支持内正计数并保留 `(S,K,L)`。” | arXiv:2606.25603v1 |
| probability-revealing sample 已建立标签+概率观测 | **A. Onak, J. Sun, Probability-Revealing Samples**, AISTATS 2018, PMLR 84，PDF p.1 及 §§1--2。项目卡 `onak_sun_2018.md`。PMLR PDF `https://proceedings.mlr.press/v84/onak18a/onak18a.pdf`。 | “只附带已命中标签的概率”不是新观测原语。该文目标是分布测试，不是完整梯度恢复。 | “我们限制为 passive sampled-label probability disclosure，并把目标改为固定轨迹梯度风险。” | PMLR 84 / Onak--Sun 2018 |
| SAMP 与任意 EVAL 是不同访问模型 | **C. Canonne, M. Rubinfeld, The Role of Access Models in Property Testing**, arXiv:1402.3835v1。Definition 1，PDF p.2。项目卡 `canonne_rubinfeld_2014.md`。 | 任何允许解码端任意查询 `q_i` 的下界或容量论证都不能直接适用于项目。 | “定理只针对 sampled labels 及其附带概率，不允许未命中标签 EVAL。” | arXiv:1402.3835v1 |
| 固定有限样本 UMVUE 的线性子空间判据 | **I. Pinelis, A Characterization of Best Unbiased Estimators**, arXiv:1508.07636v3，PDF p.2 Theorem 1。定理说有限样本中，统计量是 UMVUE 当且仅当其在由线性独立似然列生成的分块 sigma-algebra 上可测。 | 可用作 v1.5 “似然关系强制状态值相等”的一般依据。具体块的构造仍需项目证明。 | “依据 Pinelis 的有限样本 UMVUE 判据，先求似然列的线性分块，再在块上检查估计值。” | arXiv:1508.07636v3 |
| UMVUE 的线性子空间分块和独立数据组合 | **A. Kagan, Y. Malinovsky, On the Structure of UMVUEs**, arXiv:1507.02769v1，PDF pp.6--7 式 (3)--(4)，pp.9--10 Theorem 2。该文将样本空间按似然子空间的线性独立分解生成分区，并说明独立数据的 MVE-algebra 组合。期刊版本 DOI `10.1007/s13171-015-0076-5`。 | v1.5 的“二包联合解码后不一定存在全域 UMVU”可以放入一般线性分块框架。不能说该文已经证明项目的双包结论。 | “现有 UMVUE 结构理论提供判据，本文给出双包随机支持模型的五块特例和矛盾。” | arXiv:1507.02769v1；DOI 10.1007/s13171-015-0076-5 |
| 固定多项计数下无偏函数的多项式限制 | **D. Kimpara, R. Frongillo, B. Waggoner, Proper Losses for Discrete Generative Models**, NeurIPS 2023，项目 PDF p.11 Lemma A.3.1。引理说明 multinomial `M(m,p)` 下可无偏估计的函数必须是次数不超过 `m` 的多项式。 | 支持 v1.4 的完备性/可数模式多项式论证。其目标是 proper loss，不能直接替代项目的 UMVU 或容量证明。 | “多项式完备性是下界所用工具，具体消息核仍需按接口证明。” | NeurIPS 2023；项目 PDF `kimpara_2023_proper_losses.pdf` |
| 无偏有限比特量化、type 抽样与枚举编码 | **N. S. Babu, R. Kumar, S. Vatedka, Unbiased Quantization of the L1 Ball for Communication-Efficient Distributed Mean Estimation**, AISTATS 2025, PMLR 258:1270--1278。PDF p.5 Theorem 5.2、p.6 Algorithms 2--4。Theorem 5.2 给 probability vector 的 unbiased generalized type，Algorithm 3/4 做 lexicographic encoding/decoding。PMLR `https://proceedings.mlr.press/v258/babu25a.html`。 | “固定字长 + 无偏量化 + 枚举编码”已有直接先例。项目可主张具体支持/计数联合状态的 95/96 bit certificate。 | “本文不提出无偏有限量化，而是在受限 sampled-label 源上给出联合 `(S,K,L)` 的容量账本。” | PMLR 258，BibTeX 由 PMLR 页面提供 |
| 枚举型排名和逆过程 | **T. Cover, Enumerative Source Encoding**, IEEE TIT 19(1):73--77 (1973)，PDF pp.1--2 Proposition 1--2。DOI `10.1109/TIT.1973.1054929`。 | 组合排名/逆排名是经典方法。 | “容量达到性采用 Cover 型组合排名，创新性在状态空间和接口约束。” | DOI 10.1109/TIT.1973.1054929 |
| score centering 的完整词表定义 | **M. Marek, M. Ryabinin, Score Centering Stabilizes Off-Policy Reinforcement Learning**, arXiv:2609.20807v1 (17 Sep 2026)。PDF p.5 Eq. (3)--(5) 定义 `s̄=E_q[s]` 并证明减去期望 score 消除 drift。PDF p.12 Eq. (7)--(8) 讨论 top-k approximation，完整词表中心需要 sampler 分布。 | SC 公式与“减去期望 score”本身已有直接来源，且 top-k 是近似并可能带偏差。 | “本文研究 sampled-label 计数条件估计，不重新定义 SC；只把条件残差映射到固定轨迹梯度。” | arXiv:2609.20807v1 |
| 独立辅助样本的条件无偏中心 | **H. Bai et al., Regularized Score Centering**, arXiv:2611.21791v1 (16 Nov 2026)。PDF p.40 Proposition C.15、Eq. (C.38) 说明固定 behavior、固定已采响应后，独立辅助中心若条件无偏则恢复 population expectation。PDF p.50 Lemma C.27 处理有限 MC center。 | 项目的独立 C23 层与“条件均值恢复期望”有 SC 近邻。区别是项目保留原始计数并使用固定消息。 | “独立辅助层只复用条件无偏中心原则，项目增量是可逆有限载荷和风险边界。” | arXiv:2611.21791v1 |
| 独立 MC-KL/辅助 token 的条件无偏与新鲜抽样 | **Y. Zhang, On KL-Regularized Policy Optimization**, arXiv:2610.08963v1 (6 Oct 2026)。PDF p.11 Eq. (5.2)、Proposition 5.1 明确独立 auxiliary draws 的梯度在平均后无偏。PDF p.31 §D.6 说明更新后不能复用与 trainer 相关的旧 draws。 | 项目必须把“固定 learner/固定轨迹”写入理论范围，不能把单步条件无偏外推到多步训练。 | “定理覆盖固定 learner 的局部风险，fresh auxiliary draws 是多步无偏所需条件。” | arXiv:2610.08963v1 |
| SC 与 circular stratification 的耦合风险 | **Z. Liu, SN-Bridge: Stabilizing Off-Policy LLM Reinforcement Learning via Joint Self-Normalization**, arXiv:2612.08480v1 (5 Dec 2026)。PDF p.4--6 Eq. (7)、§3.3；PDF p.13--14 §A.5。文中给 `M` 个 independent shadows 的 MC-SC，并分析 circular stratified coupling，指出在某些小 `q(v)` 坐标会放大方差。 | 项目已有共享偏移反例，SC 近邻明确支持“独立层和耦合层必须分别审查”。 | “独立层的条件风险结论不适用于 circular/shared offset，耦合需单独给出协方差证书。” | arXiv:2612.08480v1 |
| Rao--Blackwell 化的梯度 MSE 支配 | **M. Paulus, C. J. Maddison, A. Krause, Rao-Blackwellizing the Straight-Through Gumbel-Softmax Gradient Estimator**, ICLR 2021，arXiv:2010.04838v1。PDF p.4 Proposition 2，p.5 Proposition 3。Prop.2 给 MSE pointwise lower bound，Prop.3 用 total variance 写出 `1/B` 缩放。OpenReview `https://openreview.net/forum?id=rklEj2EFvB`。 | 额外条件重抽降低估计误差已有 ML 先例。项目的 23/24 只能写成 conditional-count residual，不是首次梯度方差定理。 | “在固定轨迹和线性 VJP 下，我们把 Rao--Blackwell/total-variance 分解写成可逆计数载荷的具体二次型。” | ICLR 2021 / arXiv:2010.04838v1 |

## v1.5 双包 UMVU 结论的独立核查口径

### 已有理论可以支持的步骤

- Pinelis Theorem 1 给出有限样本 UMVUE 的似然分块判据。Kagan--Malinovsky pp.6--7 式 (3)--(4) 给出由线性独立似然子空间生成的样本分区，pp.9--10 Theorem 2 说明独立数据组合的 MVE-algebra 结构。
- 因此，对双包二元模型，可以先把每个观测状态写成 `z=p/(1-p)` 的似然多项式，再由相同线性块强制估计值相等。这个“由零均值对照得到状态值相等”的步骤属于一般判据的项目化使用。

### 项目特例，尚未查到同题直接先例

令 `R(z)=[((1+z)^n-1-z^n)/(nz)]^(m-1)`，`a=m(n-2)+2`。两包状态分为纯低 `YY`、纯高 `XX` 和混合 `M_t`。原有 `packet_boundary_formal.md` 的连通论证应保留以下范围限制。

1. 只把完全落在中心幂次区间的混合状态配对纳入中心块。含 `z^1` 或 `z^(2a-1)` 的边界状态必须单独处理，不能直接并入中心。
2. `YY`、`YM_1`、`XM_{a-1}`、`XX` 由最低和最高幂次分离。中心混合块由中间幂次的正系数关系连通。按交换等价合并后，得到五个观测值块是项目推导，不是 Kagan--Malinovsky 的现成结论。
3. 无偏目标应明确是首层频率或其线性泛函。若目标改成已知概率表下的条件均值，或允许绝对概率查询，结论会改变。
4. 多标签推广通过二元面事件乘以外部质量因子，需要在论文中写清极限和平方可积性。它不是“词表越大越自动成立”。

### 可反驳点

- 共同固定支持时，合计层数可恢复条件充分性，不能套用跨随机支持的无 UMVU 结论。
- 额外共享随机、公开时钟、逐表可变码本、精确未命中概率查询会改变似然空间和码字空间。
- `C=L/(mn)` 是全局频率的无偏估计，因为 `E[L/(mn)]=E[K/n]`。它等于 `E[K/n | S]` 只在固定/给定支持的条件目标下成立。论文必须分别写 `E[C]` 和 `E[C|S]`，避免把 observed-support conditional mean 写成完整词表概率恢复。

## 固定长度、量化和 SC 的优先权措辞

### 不应使用

- “首次提出条件化/Rao--Blackwell 化/分层重抽。”
- “首次提出无偏固定字长量化或枚举编码。”
- “证明 score centering 在真实 LLM 训练中必然降低方差或提高奖励。”
- “96 bit 是所有编码器、所有侧信息模型下的最优通信量。”
- “23/24 是完整梯度方差下降比例。”

### 可考虑使用

> 在 passive sampled-label、固定码表、逐支持无偏、无额外概率查询、固定 96 bit 可逆恢复 `(S,K,L)` 的接口下，我们给出该接口的状态容量证书，并将条件计数残差通过固定轨迹的线性 VJP 映射为可审计 Gram 二次型。条件均值、分层重抽、无偏有限量化和枚举编码均作为既有组成部分引用。

> v1.5 的新理论对象是同一未知概率表下两个独立随机支持包的联合观测。我们给出一个项目特例，证明在 `n≥3,m≥2` 的指定比较类中不存在同时对所有参数达到统一最小方差的 UMVU 估计量。该结论依赖完整 `(S,K,L)` 观测、逐表无偏、平方可积和禁止额外侧信息等条件。

## 需要由主任务补入 BibTeX 的条目

1. Basu 1958，含重印 DOI `10.1007/978-1-4419-5825-9_17` 和 ISI 记录链接。
2. Finke et al. 2026，arXiv `2606.25603v1`。
3. Douc, Cappé, Moulines 2005，arXiv `cs/0507025v1`。
4. Kool, van Hoof, Welling 2020，arXiv `2002.06043v1`，ICLR 2020。
5. Onak--Sun 2018，PMLR 84。
6. Canonne--Rubinfeld 2014，arXiv `1402.3835v1`。
7. Pinelis 2015，arXiv `1508.07636v3`。
8. Kagan--Malinovsky 2015，arXiv `1507.02769v1`，期刊 DOI `10.1007/s13171-015-0076-5`。
9. Kimpara--Frongillo--Waggoner 2023，项目 PDF `kimpara_2023_proper_losses.pdf`。
10. Babu--Kumar--Vatedka 2025，PMLR 258:1270--1278，PMLR 页面有官方 BibTeX。
11. Cover 1973，DOI `10.1109/TIT.1973.1054929`。
12. Marek--Ryabinin 2026，arXiv `2609.20807v1`。
13. Bai et al. 2026，arXiv `2611.21791v1`。
14. Zhang 2026，arXiv `2610.08963v1`。
15. Liu 2026，arXiv `2612.08480v1`。
16. Paulus--Maddison--Krause 2020/ICLR 2021，arXiv `2010.04838v1`。

**状态** `IN_REVIEW`。本文件没有下载或新增 references，也没有修改实验协议。所有“项目推导”均需在主文中保留假设、证明和反例边界。
