# ICML 2027 · 从精确中心到有限抽样的代价

双语稿 0.6 · [D19-C 图 2](#d19) 已接入[中英文稿](decisions.md)。[D13-A 机制图](#d13) 的逐列算例可通过提交 `af22e42` 查阅。[D12-A 方法](#d12)、[D11 图面与引言](#d11)、原始提案及 0.1、0.2 的修订经过按顺序保留。首稿及其页码以提交 `c3f810b217241fb664ca822570212e308b704e07` 为准。[英文稿](paper.pdf) · [中文稿](paper_zh.pdf) · [证据矩阵](blueprint.md)

## D19

**TASK-070 · 作者选定 D19-C，已接入双语稿。** 底稿为 `af22e42`。此次改图连接 §4.1 的计数合并与 §4.2 的联合编码，对应 [C05、C13、C15](blueprint.md) 和 [命题 3](paper.tex#L274)。[中文第 6 页](paper_zh.pdf#page=6) · [英文第 5 页](paper.pdf#page=5) · [决策](decisions.md#d19) · [核对记录](research_audit.md#d19)

- 图 2a 沿用 D13 的 24 层算例。先读原始六抽，再读 23 份条件重抽之和，按列相加。图中只给原始计数和合计计数连向同一张票，学习器从票中还原两组权重。
- 图 2b 横轴是条件重抽次数 $m-1$，纵轴是联合恢复 $(K,L)$ 的最小定长码长。用阶梯表示四档精确位数，橙色区间对应 18–23 次。实心圆与菱形分别标在重抽 23 次和 24 次处。表 1 按总层数 $m$ 比较三个恢复目标。
- §4.1 将逐列计数改写成逐层计数，保留给定集合后的二项分布、条件均值和一次实现。§4.2 说明 23 次重抽加原始层共 24 层。§6 的开头回指图 2a。

**中文图注**　一张 96 位的票，两种估计。a. 原始六抽中有 2 个加号，23 次条件重抽中共有 31 个。b. 当 $n=6$、$V=151{,}936$ 时，要同时恢复 $K$ 和 $L$，重抽 23 次恰需 96 位，再重抽一次就要 97 位（命题 3）。

**English caption**　One 96-bit packet, two estimates. **a.** The 23 conditional redraws add 31 occurrences of `+` to the original two. **b.** For $n=6$ and $V=151{,}936$, exact recovery of $(K,L)$ requires 96 bits at 23 redraws and 97 bits at 24 (Proposition 3).

## D15

双语稿 0.6 从 0.5 修订。作者本轮直接授权改写实验部分并保留缺项。英文第 6–7 页和中文第 9–10 页从图 2 的两套权重进入全参数误差。先解释配对、聚合和重抽方式，再讨论总降幅、两次反向个例与信息成本。在 §7 和附录 F 更新硬件与快照来源。已审查的数据表沿用，待补结果用源码 TODO 标出。

| 证据问题 | 本稿处理 | 补证和范围 |
|---|---|---|
| 相同六抽和载荷下总误差降低多少 | 0.6B 开发和 1.7B 确认分别给出总 MSE 及区间 | 已有参数点与完整 Gram 可复算。每个模型中统计单位是题组。 |
| 相同命中集合内剩余误差是否接近 1/24 | §6 明确分母和理论预测，源码预留条件均值 | 14B 新版在各复本自身的命中集合上枚举条件期望并反传，报告两个配对能量、差值和区间。对 0.6B 和 1.7B 的原有快照作同样分解还需要重放和新算条件均值方向。 |
| 原文不同信息条件下的近似有多大误差 | 原文提供研究动机，定量主表使用同一批本项目轨迹上的原损失 | 14B 同权条件下 Top-k 比例补尾在理想算术且分母保护未触发时退化为全词表中心化。若主张离策略的默认 Top-128 效果，可在 1.7B 原快照先补一列 Top-128。 |
| 训练表现或跨硬件效率是否改善 | §7 交代配对硬件、舍入和外推条件 | 只有另行比较真实更新、留出表现和完整训练成本时才回答。现阶段围绕固定模型的恢复误差。 |

图 3 中两个已有点使用不同题组和各自的普通得分 A32；新 14B 点与采样端同权，应单列参数状态，避免连成规模趋势曲线。图 3 的实测值只在复核完成后更新。D14 中的历史快照设计由[同权版](../experiments/EXP-003/v0.5/protocol_freeze.md)替代。

## D14

**TASK-065 · 0.5 第三部分的实验设计讨论。** [原文及数据核对](research_audit.md#d14) · [中文图样](figures/figure_3_reconstruction_zh.pdf) · [英文图样](figures/figure_3_reconstruction.pdf) · [重绘入口](figures/figure_3_reconstruction.py)

### §6 开头与图 3 提案

> 图 2 中，一张票给出了两组权重。在真实的语言模型里，把第一组换成第二组，重建的梯度能更接近全词表得分中心化的梯度吗？为单独测量这一步的影响，我们固定学习器、回答和奖励，让两种方法共用每个位置的六次辅助抽样。每种估计都只能读取一条 12 字节的消息。我们比较它们与全词表参考梯度之间的平方距离，计算覆盖模型的全部参数。
>
> In Figure 2, the learner recovers two sets of weights from one message. How much closer does pooling bring the estimated gradient to the full-vocabulary score-centered gradient of a language model? We fix the learner, responses and rewards, and use the same six auxiliary draws at each position. Each estimate uses 12 bytes per position per replica. We measure squared distance to the reference across all model parameters.

接着交代每个快照的题组数、每题 8 条回答、每题两份复本和种子内配对重抽。在给出实测值之前说明分母。式 (11) 中 $23/24$ 是理论可消除部分的份额。图 3a 的分母是原始六抽的总 MSE。1.7B 上，固定三条已训练轨迹时，误差从 2,208,326 降到 1,207,716。95% 区间与 5% 门槛的比较仅用于确认集。保留两次单复本反向结果并用实测分解（公式标签 eq:realized）解释交叉项，保留整道题作为统计单元。

![图 3 实验对照候选](figures/figure_3_reconstruction_zh.png)

**图注提案**　同一批辅助样本能带来多少改善？(a) 固定轨迹，比较原始六抽与合并原计数和 23 次条件重抽的估计。每份复本在每个有效位置均使用 12 字节。圆点依次对应三个种子。菱形给出先合并 MSE 再算出的降幅。区间来自 5,000 次种子内题级配对自助重抽样。(b) 1.7B 上四种方法相对全词表得分中心化的梯度重建 MSE。菱形表示三个种子等权的 MSE。单标签和 Top-32 都用学习器分布补尾。Top-32 传输 32 个编号和对数概率，共 256 字节。开发与确认使用不同题目。

**Caption**　How much can we gain from the same auxiliary draws? (a) Pooling the original counts with 23 conditional redraws changes the full-gradient MSE at 12 bytes per valid position per replica. Circles show seeds in order. Diamonds show the reduction computed from aggregate MSEs. Intervals use 5,000 paired question resamples within seeds. (b) Error against the full-vocabulary SC gradient on Qwen3-1.7B. Diamonds show equal-seed mean squared errors. The single-label and top-32 methods allocate tail mass according to the learner. The latter sends 32 IDs and log probabilities in 256 bytes. Development and confirmation use different questions.

图 3 可接在误差定义之后。建议把表 2 的置信区间写进正文，表 3 改列每个位置的输入信息、抽样次数、额外计算与字节，附录 F 保留原始 MSE。图注复核时明确所有成本只覆盖辅助载荷。14B 在工作表留空，待独立审查后再加入数据点。图中避免用曲线连接两个规模。

### 第四部分 §7 局限性提案

> 每个种子的梯度测量使用两张昇腾 910B2。Marek 与 Ryabinin 报告，他们的实验主要运行在每节点配有八张 H100 SXM 的系统上。我们在相同的硬件配置下固定回答和学习器，比较不同重建方法。跨平台比较还涉及数值精度、采样器与学习器的失配方式、批量和生成长度。我们报告的是给定这些快照的梯度误差。两条反向计算路径可能共享舍入误差。实际训练中的速度、成本和奖励变化仍需在匹配的训练配置下测量。
>
> We used two Ascend 910B2 devices per seed. Marek and Ryabinin report running their experiments primarily on nodes with eight H100 SXM GPUs (Appendix B.3). Our paired comparisons hold the learner, responses and hardware fixed. Differences in arithmetic, policy mismatch, batch size and generation length limit comparisons across systems. The two backward paths may share rounding errors. Estimating training speed, cost or reward effects would require matched training runs.

在附录 F 保留设备分工、CPU 上的 JAX 求导、BF16 前反向、FP32 累积和 FP64 Gram。公开对照表采用原算法在本项目轨迹上的重算值。原论文的准确率图引用于动机与相关工作。

### 14B 可选择的证据

| 方案 | 具体操作 | 能回答什么 | 条件与代价 |
|---|---|---|---|
| **A · 推荐，固定轨迹加机制检验** | 用三个普通得分第 32 步快照。在相同回答上保留全词表参考、原始六抽、合并计数、单标签补尾与 Top-32，增加原文默认的 Top-128，再算每份复本的 $U_q$。 | 对齐既有总误差比较，并直接检验命中集合固定后剩余计数误差是否符合 $1/24$ 预测。 | 沿用 12 个方向时，每个混合题组新增 1 个 Top-128 和 2 个条件均值方向。需验证数值精度、内存和时长。条件均值作为诊断，单列其所需信息。 |
| B · 固定轨迹复验 | 延用 1.7B 的全词表参考、六抽、合并计数、单标签和 Top-32。 | 复验相同预算下的总误差降幅。 | 额外计算最少。理论中的条件均值及默认 Top-128 缺实测。 |
| C · 多步学习对照 | 从共同初始权重分别训练六抽、合并计数、原文 Top-128。固定行为采样时共享题序、回答、行为概率与奖励，独立维护学习器和优化器。 | 在本项目设置中估计更新方式对留出表现的影响。 | 新增三臂多种子训练。需新冻结留出终点、算力、训练评估和环境。仅将一个 SC 臂与现有普通得分臂比较，无法判断条件重抽的训练增益。 |

**A 的测量原理**　对每个位置的每份辅助复本，在同一命中集合 $S_h$ 上，枚举六抽可能的正计数向量，用条件概率求均值 $\mu_{h,S_h}$。将这些行沿同一模型和相同系数反向传播，得到 $U_q$ 的数值参照。令 $M$ 为原始六抽估计，$C_g$ 为合并估计。报告两个不同的问题。

- 总误差下降多少。用全词表数值参照 $G_0$，沿用 $\widehat\delta=1-\overline{\|C_g-G_0\|^2}/\overline{\|M-G_0\|^2}$。
- 同一命中集合内还剩多少计数误差。理想模型给出 $\mathbb E\|C_g-U_q\|^2=\mathbb E\|M-U_q\|^2/24$。配对估计两边，并汇报差值和区间。分母有充分精度时再报告两个整体平均的比值。零信号组保留。数值容忍度和等效性判断需在观察数据前确定。仅凭区间覆盖 $1/24$ 无法宣称验证等效性。

三种选择均需在新实验前界定题目使用历史、预算、主次指标与复核流程。当前图样和文字只覆盖已审查的 0.6B 与 1.7B。

## D13

**TASK-064 · D13-A 已接入双语稿 0.5 的 §4.1。** 以 0.4 的图 1a、定理 1 和式 (8) 为依据。图中的数量来自五符号算例，模型实测在 §6。[中文图](figures/figure_2_packet_zh.png) · [英文图](figures/figure_2_packet.pdf) · [中文图注](paper_zh.tex#L259) · [英文图注](paper.tex#L226)

作者要求避开横向长线。参考本地 figures4papers 中 Dispersion 的并排编码单元、RNAGenScape 的局部变换和 VIGIL 的就地标注，采用 23 个窄列和两条短斜箭头。每列一个大圆点对应一次额外出现。票面沿用图 1 的本地 Ideogram 素材。两种频率直接写成解码公式。§4.1 解释样本值与均值，§4.2 再用这个例子解释联合编码。图面与正文的核验见[分节审查](research_audit.md#d13)。

| 候选 | 图面与位置 | 读者可以核对什么 | 取舍 |
|---|---|---|---|
| A · 一张票，两种估计，已选 | §4.1 式 (8) 附近。展开原始计数和 23 列条件重抽，按行求和，再从一张票恢复两种频率。 | 同一批六抽如何同时得到原始加号权重 $2/6$ 和这次合并的 $33/144$。 | 紧接图 1。图注交代每个位置、每份复本的辅助载荷，正文说明额外重抽。 |
| B · 两架天平 | §3 式 (5) 附近。端点是加号的两个可能权重，圆面积对应条件概率，支点为条件均值。 | 将右括号换成等号时，支点从 $1/4$ 移到 $1/5$。 | 适合引出命中集合的随机性。一个权重的变化对全参数风险的影响还取决于得分差，见式 (2)。 |
| C · 两个额外计数 | §4.1 讲解条件律时，用四个命中符号列出十种直方图。 | 为什么两次都给加号与加减号各分一次的概率分别是 $32/83$ 和 $12/83$。 | 对复现最有帮助。需要从五符号切换到四符号，并解释无序对。 |
| D · 天平与票 | §3 到 §4 的通栏图，先 B 后 A。只接续含右括号的那一行。 | $1/4$ 是加号权重的条件均值，$33/144$ 是用 24 层计数得到的一次实现。 | 同时说明目标与近似的关系。排版需要给计数矩阵留足宽度。 |

**A 的图注提案**　六次抽样恰好命中五个不同符号。给定这个集合，每个符号各占一次，剩下一次按命中项的相对概率分配。橙色标出每列的重复项。图中加号在 24 列中重复了 9 次，故合计出现 $24+9=33$ 次。发送端额外重抽 23 份计数，将原始计数和合计联合编码。学习器从每个有效位置、每份复本的同一张 12 字节票中恢复两种频率。

**核对**　图 A 固定图 1a 所示的前两列，其余 22 列按相同条件律生成示例，随机种子为 0。按图中符号顺序，$K=(2,1,1,1,1)$、$L=(33,29,25,29,28)$。用五个有序示例编号和实验词表大小运行[编解码器](../experiments/EXP-002/v1.4/code/packet_codec.py#L108)，将 $K,L-K$ 压入 12 字节，再从[解码端](../experiments/EXP-002/v1.4/code/gradient_c23.py#L8)恢复 $L/144$。合并分母的 144 个计数共享同一个命中集合。

图 B 以 $1/6$ 和 $1/3$ 为两个端点，按两组条件概率 $(1/2,1/2)$、$(4/5,1/5)$ 加权。图 C 采用概率比 $4:1:1:1$。独立枚举三组命中集合的全部相容有序序列，对照[条件计数实现](../experiments/EXP-002/v1.4/code/c23.py#L13)的 5、5、10 种状态，每一项的概率绝对误差均小于 $10^{-12}$。图 C 的三角表包含上三角与对角线，每个可行直方图只计一次。

从仓库根目录运行下列命令，可在指定目录复现图 2 中英文 PDF、SVG 和 PNG。历史分镜保存在本机私有工作区。

```powershell
python -B projects/generalized-score-centering/writing/figures/figure_2_packet.py --out-dir ./replot
```

## D12

**方法篇分节审阅 · TASK-063 · 底稿 0.3 · 作者确认 A。** 这一轮决定中英文 §2 的起笔、§3 如何引入定理 1。D04-A 指定的联合下界、§4 推论 2 先于编码命题 3 的顺序、D11-A 指定的实测位置均已确定。[中文稿](paper_zh.pdf#page=2) · [英文稿](paper.pdf#page=2) · [局部核对](research_audit.md#d12)

### 三种开头

| 方向 | 可用开头及段落安排 | 收益与代价 | 依据与适用场景 |
|---|---|---|---|
| A · 从一次重复到完整梯度，已选 | “图 1a 中，两行记录命中了相同的五个符号。上排多出一个加号，下排多出一个减号。如果分别用这两行估计中心，整组梯度会相差多少？”先计算差向量，再把这个问题推广到全部位置。 | 用图中现成的变化解释为什么需要在参数空间度量误差。须分清比较两个单层估计和对所有层取平均。 | [图中两行](figures/figure_1_redraws.py#L57)与[式 (2)–(3)](paper_zh.tex#L126)。适合紧接引言。 |
| B · 从信息约束到共同下界 | “固定同一批辅助样本。一个估计器只能读到抽样编号，另一个还可以使用命中符号之间的概率比。两者各自能把重建方差降到多低？”先给目标和两类规则，再用图 1 解释条件均值。 | 更早交代定理的比较范围。读者先要处理无偏性、条件均值有界和各行独立变化三项要求。 | [式 (4) 与定理 1](paper_zh.tex#L149)，C14、C25、C26。适合强调最优性针对哪一类规则。 |
| C · 从多一次查询切入 | “主轨迹里的 token 已经知道了。为什么不能把它也放进概率比的查询集合？”先用二元例子展示额外信息能改变下界，再回到辅助命中集合。 | 直接回应接口是否合理。读者须从五符号例子切换到二元问题，并区分知道编号与查询概率比。 | [附录 A 的主动作反例](paper_zh.tex#L503)。适合优先回应信息假设过强的质疑。 |

### A 的试读段落

> 图 1a 中，上排有两个加号，下排有两个减号。假如分别用这两排样本估计中心，整组梯度会相差多少？固定采样器、学习器、回答和更新权重，并在其余位置沿用相同的辅助样本。在图示位置，两次计算都从同一个已生成 token 的得分中减去六个辅助得分的均值。均值中的五项相同，只有一项从加号的得分换成了减号的得分。

> In Figure 1a, the top row contains two plus signs and the bottom row two minus signs. How far apart are the two gradient estimates we would obtain by using each row in turn? Fix the sampler, learner, responses and update weights, and use the same auxiliary draws at every other position. At the position shown, both estimates subtract the mean of six auxiliary scores from the score of the same generated token. Five terms in the mean agree. Only the score of the extra plus sign changes to that of a minus sign.

在位置 $h$ 以外沿用相同的辅助样本。记 $M_+$、$M_-$ 为分别采用两排计数算出的整组单层估计。按下排减上排，

$$
M_- - M_+ = \frac{\alpha_h}{6}(s_{h,+}-s_{h,-}).
$$

若两个得分向量相同，这次替换对梯度的影响为零。两者相距越远，在同一个非零权重下，梯度改变量的范数就越大。式 (1) 解释为什么要减去中心，式 (2) 说明固定轨迹后每个位置怎样作用于同一组参数，式 (3) 把单次差异带到平均平方误差。

### §3 的转折与 §4 的回答

> 给定命中集合，对各种可能的重复项取条件平均，就能消去由“哪个符号重复”引起的波动。我们只要求最终的整组梯度估计对每张概率表都无偏。利用同样的信息，一个联合处理所有位置的估计器能否让各处的误差彼此抵消，连命中集合变化带来的方差也一起降低？

> Averaging over the possible repeats removes the variation due to which symbol repeats. We require only the final gradient estimate to be unbiased for every table of sampling probabilities. Could an estimator that processes all positions jointly offset errors at one position against those at another and reduce the variation across observed sets as well?

在 §3 分开说明两步。第一步分解样本均值 $M$ 的方差。第二步证明，所有符合 §2 假设的规则在给定全部命中集合 $S$ 后，都有相同的条件均值 $U_q$。第二步才把 $U_q$ 的方差变为整类规则的下界。证明时固定集合内的比例，把集合外的概率质量压到趋近于零，再按命中集合的总大小归纳。[证明](paper_zh.tex#L207)

可用以下等式解释图 1a 的两排记录。给定所有位置的命中集合，独立重抽一次各位置的计数，由此得到另一份单层估计 $M'$。在理想算术下，

$$
\tfrac12 \mathbb E_q\|M-M'\|^2
=\mathbb E_q\|M-U_q\|^2=R_W .
$$

两份估计共用命中集合。图中只画出一个位置的一次可能变化，等式对所有位置的条件重抽和集合取平均。§5 的两个独立消息包各自抽取集合，属于另一种观测。此处的等式可由推论 2 的条件独立性直接推出，供讲解使用。

§4 先回答如何用有限计算接近这个下界。将原计数与 23 份条件重抽计数合并，保留 $R_B$，把 $R_W$ 降至 $R_W/24$。然后再解释为什么在指定词表、可逆码本和联合恢复目标下，24 层恰好能装进 12 字节。每位置、每复本的消息预算与额外计算分别交代。[推论 2](paper_zh.tex#L269) · [命题 3](paper_zh.tex#L311)

### 0.4 修订对照

| 作者确认的要求 | 实际落点 | 验收方式 |
|---|---|---|
| 先算加号换成减号的影响 | [中文 §2](paper_zh.tex#L107) · [英文 §2](paper.tex#L77) | 按下排减上排，核对中心项的负号、位置权重与六抽分母。 |
| 讲清单次变化与平均风险 | [中文 §3](paper_zh.tex#L177) · [英文 §3](paper.tex#L147) | 第一次比较只改变一个位置。第二次给定整组命中集合，逐位置独立重抽计数，再对集合和计数取期望。 |
| 追问联合估计能否突破下界 | [中文定理前](paper_zh.tex#L186) · [英文定理前](paper.tex#L156) | 先展示 $U_q$ 可达到 $R_B$，再从整组无偏推出所有合格规则共享条件均值。 |
| 接回采样与有限消息 | [中文 §4.1](paper_zh.tex#L267) · [英文 §4.1](paper.tex#L233) | 由式 (2) 的仿射形式说明先合并频率再映射等于梯度估计取平均。核对推论 2、式 (11) 与表 1 的三个不同量。 |

对应[证据矩阵](blueprint.md) C01、C05、C13–C15、C18、C25–C27。上方试读段保存讨论时的写法，实际双语表述见表内源码。前一版可在提交 `da879f5` 和本机 draft-03 目录中查阅。

## 开篇的原始提案

> Give every possible continuation the same reward. A learner should have no reason to prefer one next token over another. Yet when the sampler and learner disagree, the expected score update can still move the learner toward the sampler. Score centering removes this drift by subtracting the sampler’s mean score. In practice, a learner may have only a few auxiliary tokens with which to estimate that mean. How much noise must this estimate introduce?

紧接一个解释为何值得研究的例子。拿同一个前缀，独立辅助抽样命中 A、A、B、C、D、E。学习器知道 A 重复了一次。假如只看到编号，A 的这次重复就是数据中的全部相应证据。采样端还知道这五个标签的相对概率，因此能算出给定五个标签都出现时，每个标签成为重复项的概率。它可以重抽“谁重复了”，始终保留“谁出现了”。在六个标签全异或完全相同时重复次数已定，无法靠这一步再降噪。

**提案中的转折句**

> The empirical average is already optimal for a learner that sees only token identities. The sampler can do better because it knows something the learner does not: how likely each observed label was to repeat.

修订稿把这里的恒定回报具体化为正回报，先让读者判断学习器应偏好哪个 token。D06-A 将第 1 页的提问改为比较两种信息条件下的最小方差。第 2 页区分前缀上的期望和固定回答后的辅助期望。实测整组恒奖时系数为零，漂移论证由前缀分解承担。[实际开篇](paper.tex#L51) · [两种期望](paper.tex#L72)

## SC 原文怎样把读者带到这里

| 原文证据 | 原作者的问题与答案 | 对本稿的约束 |
|---|---|---|
| [Marek 与 Ryabinin，第 3–4 页，§3、图 2](../references/papers/marek_2026_score_centering.pdf#page=4) | 固定离线老师的监督学习可以容忍较大差异。在线更新时老师随学生移动，小失配可能在反馈中累积。作者在 Countdown 上改变奖励方式和是否刷新采样器。 | 先给一个与更新方向直接相关的失败现象。本文只在动机中介绍训练动态。 |
| [原文第 5 页，§4，式 (3)–(5)](../references/papers/marek_2026_score_centering.pdf#page=5) | 在同一前缀下拆出平均奖励乘平均分数这一项，减去采样器下的分数均值后保留采样分布下的协方差。 | 目标写作恢复精确 SC 的固定轨迹更新。采样分布和学习器分布有别。 |
| [原文第 6 页，§4.1](../references/papers/marek_2026_score_centering.pdf#page=6) · [附录 A.1，式 (7)–(8)](../references/papers/marek_2026_score_centering.pdf#page=12) · [图 5](../references/papers/marek_2026_score_centering.pdf#page=15) | 传采样器 Top-k 头部，再按学习器的相对概率补尾。论文报告其设置下 k=32 和 128 的训练表现接近全词表版本。 | 讨论真实的紧凑对照。单列整行存储、Top-32、独立抽样三种信息。 |
| [Bai 等，§5.2 与图 4](../references/papers/bai_2026_regularized.pdf#page=11) · [命题 C.15 的论证](../references/papers/bai_2026_regularized.pdf#page=41) | 用与回答独立的辅助动作估计中心，固定响应后取辅助抽样期望，能恢复相应的精确中心更新。作者在其设置中得到有利于 MC 的训练结果。 | 将独立 MC 作为起点。训练表现与固定轨迹恢复误差分列。 |
| [Basu，1958，§7，原刊第 292 页](../references/papers/basu_1958_sampling_replacement.pdf#page=6) · [Babu 等，2025，§5](../references/papers/babu_2025_unbiased_quantization.pdf#page=5) | 对已采中单位及其概率做条件化，以及无偏类型量化和枚举编码，都已有先例。 | 新颖性候选要落到谁能看到哪些信息、所有无偏竞争者的可改善部分、有限可逆消息和实测全参数风险之间的联系。 |

## D03-A 的四条故事线

| 环节 | 0.2 执行内容 | 相对于 0.1 的改动 |
|---|---|---|
| Problem | 精确 SC 消除前缀漂移，独立 MC 在期望上恢复精确更新。即使满足无偏性，同一回答仍会因辅助抽样而有不同的梯度。 | 第 1 页引出问题和六抽例子，第 2 页式 (1)–(4) 定义漂移、目标和可见信息。 |
| Insight | 命中哪些标签与每个标签出现几次，是两种不同的随机性。只读编号时经验频率具有最小方差。允许使用已命中项的相对概率时，所有合格估计器仍共享同一支持条件均值。 | 第 3 页定理 1 把单行结论推广到可跨位置联合编码的固定轨迹。 |
| Method | 先给所有合格规则的可改善风险上限，再给保留 MC 原计数且在同样 96 位内实现 24 层的具体构造。 | 第 4 页推论 2 先于编码命题 3。第 5 页定理 4 解释双包，附录 A、B、D 分别给信息反例、双包证明和替代耦合。 |
| Validation | 先展示可改善比例随分布变化的精确例子，再报告固定轨迹的实测降幅、数值敏感性、额外 23 次条件抽样及强对照。 | 保留原有表格和失败实例。将两个独立包分别评分与双包联合解码清楚区分。 |

## 已采用的主定理与证明

令固定轨迹包含有限个位置 $h=1,\ldots,H$。主行动、上下文、奖励、系数、学习器、线性映射 $A_h$ 与常量 $b$ 全部固定。目标为 $G(q)=b+\sum_h A_hq_h$，其中 $q_h$ 是行为分布。SC 下取 $A_h=-\alpha_hJ_h^\top$、$b=\sum_h\alpha_hJ_h^\top e_{a_h}$。第一个期望对给定前缀的实际动作及回报取，以下风险分析则固定整条主轨迹，只对独立辅助抽样与协议随机性取期望。

每位置从 $q_h$ 独立有放回抽 $n$ 次，位置间独立，得计数 $K_h$ 与命中集合 $S_h$。$K,S$ 分别表示所有位置的计数和集合。定义

$$
M=b+\sum_h A_hK_h/n,\qquad U_q=E_q[M\mid S],\qquad
R_q(T)=E_q\|T-G(q)\|^2.
$$

同一个规则须对所有可以逐行独立变化的正概率表 $q$ 无偏且二阶矩有限。允许跨位置联合编码，给定计数后输出均值须一致有界。给定主轨迹时，固定已生成行动不能作为额外概率查询。实际模型会绑定概率行，结论只覆盖仍满足上述全族无偏条件的规则。

**第一层，只有标签。** 给定 $K$ 后，辅助编号的顺序分布与 $q$ 无关。若无其他依赖 $q$ 的信息，$E_q[T-M\mid K=k]=d_k$ 是常向量。将无偏误差按联合直方图展开，是每行次数为 $n$ 的多齐次多项式。各行独立缩放到正锥后恒为零，所有单项式系数均为零。于是 $E_q[T\mid K]=M$。条件方差分解给出每个固定投影上的最小方差及整体 MSE 下界。

**第二层，只增加命中项之间的比例。** 允许 $E_q[T\mid K=k]$ 除计数之外依赖每行已命中项的相对概率。给定支持元组 $S=s$ 的正计数条件律也只依赖这些比例，因此 $g_s=E_q[T-M\mid S=s]$ 只依赖它们。固定目标支持和内比例，把每行支持外的概率质量压到 $\epsilon$，满支持行保持原分布。任一行出现外部命中的概率至多 $Hn\epsilon$（对全部行求并集），一致有界保证对应贡献趋于零。按各行支持大小之和归纳，真子元组的贡献已为零，所余目标元组的概率趋于正数，且 $g_s$ 沿路径恒定。故对每个可达支持元组均有 $E_q[T\mid S]=U_q$。

**推论，什么噪声无法消掉。** 记 $R_B=E_q\|U_q-G(q)\|^2$，$R_W=E_q\|M-U_q\|^2$。对每个上述比例规则 $T$，

$$
R_q(M)=R_B+R_W,\qquad R_q(T)=R_B+E_q\|T-U_q\|^2\ge R_B.
$$

允许精确传递比例时，按支持枚举即可实现 $U_q$。只给固定码长时，仍可逐个竞争者比较。独立条件重抽 23 层加原始层给 $R_q(C23)=R_B+R_W/24$，由此

$$
R_q(M)-R_q(C23)=\frac{23}{24}R_W
\ \ge\ \frac{23}{24}\bigl[R_q(M)-R_q(T)\bigr].
$$

这个结果给出同一行配置下的**加性误差下降量**保证。$R_W=0$ 时只用等式。该证明允许更好的编码器存在，也允许竞争者在某些行上比 MC 更差。保留原计数且消息为 96 位只是该比较类的一个子类。96 位最优风险的严格缺口、统一最优编码器和多步训练收益均不在主张范围中。

**反例的作用。** 条件于支持的结论依赖比例限制，可读绝对质量会有跨支持抵消。就算给定相同解码格点，更换重抽耦合也可能降低条件方差。同一未知行的两个独立包属于另一个实验，强制共享参数后多齐次论证失去逐行独立缩放的条件。两份估计仍可取均值。合计丢失似然信息、完整双包缺少全域 UMVU 各有独立证明。[比例核复核](reviews/prewriting_math_review.md#L22) · [固定轨迹风险](reviews/prewriting_math_review.md#L125) · [双包证明](paper.tex#L446) · [绝对质量反例](paper.tex#L435)

## 证据矩阵增量

| ID | 采用范围与证据 | 状态 |
|---|---|---|
| C25 | 标签独占输入下 MC 的全参数风险下界。联合直方图完全性，固定轨迹辅助随机性。[识别证明 §2.1](../experiments/EXP-002/v1.4/theory/identification.md#L17) | 单行已有，产品族扩展已获独立数学复核，属于标准完备性推论。 |
| C26 | 比例规则的共同条件均值与 $R_B$ 下界，允许跨位置联合规则。[比例限制 §2.2](../experiments/EXP-002/v1.4/theory/identification.md#L46) | 乘积推广见上文，独立数学复核支持。须保留全族量词、有界性和可见信息。 |
| C27 | 理想算术下，至少达到任一合格规则可获得的加性风险下降量的 23/24。[推论 2 和式 (9)–(11)](paper.tex#L206) | 作者已确认，结论由 C26 与独立层协方差等式推出。实测相对降幅采用 MC 总风险作分母。 |
| C28 | 六抽二元标量下，$p=1/2$ 时总降幅为 $299/384$，约 77.86%。$p=1/100$ 时约 2.39%。[精确表达式 §5](../experiments/EXP-002/v1.4/theory/identification.md#L151) | 以有理数枚举二项计数、按三个支持事件条件化并卷积 24 层，独立核对两例。作用是展示理论分母。 |
| C08、C09、C19–C22 | 固定轨迹 MSE 降幅 0.6B 开发 30.09%，1.7B 确认 45.31%。1.7B 的 256 B Top-32 MSE 9,375，12 B C23 为 1,207,716，MC6 为 2,208,326。[均值表，行 23–29](../experiments/EXP-002/v1.5/metrics.csv#L23) | 既有审计通过。Top-32 比例尾和可见绝对质量对照另列。实验未直接测得 $R_B$ 和 $R_W$ 的真值。 |

## D04 · 作者选定 A，保留备选方案供追溯

当时的英文题目为 *How Much Noise Can We Remove from Monte Carlo Score Centering?*，后由 D05 第 2 项取代。下列为 D03-A 下的三种写法和原篇幅预算。

| 方案 | 除去摘要后的主要顺序 | 主要优势、代价与篇幅预算 |
|---|---|---|
| **A · 给出可消除噪声的上限** | 漂移与独立 MC → 只读编号下界 → 概率比例下界 → 23/24 加性改善保证 → 96 位构造 → 双包边界 → 受控验证 | **推荐**。同一问题串起定理和测量。正文约 7.3 页，双包保留主文命题、同总数例子及证明思路，完整证明进附录。严格声明新比较类条件，保留高带宽强对照。 |
| B · 只承诺单行，逐位置合成 | 漂移 → 五个标签谁重复 → 单行最小方差与比例核 → 逐行独立估计器的总梯度 → 96 位 → 双包与实测 | 正文约 6.7 页。更易读，去掉联合编码的扩展主张。适合希望紧贴已用逐行实现时。 |
| C · 让最优性失效成为结尾 | 漂移 → 编号与比例的保证 → 固定协议的 96 位与实测 → 单包最优和双包不可能性的完整证明 → 可改善量的适用范围 | 正文约 7.8 页。保留较长统计证明，结尾有反例力度。代价是两套最优性量词及相应读者负担。 |

## 修订验收

| 作者要求 | 0.2 落实及核验 |
|---|---|
| 先解释漂移，找到 MC 已经解决的问题 | 题目与摘要改为 MC 降噪，§1–2 分清回报漂移和辅助抽样误差。原文及近邻定位见上表。 |
| 允许联合编码，给出改善上限 | §3 证明只对最终梯度要求无偏。§4.1 分别写出最大加性改善量和相对总风险降幅。附录 A 验算 77.86% 与 2.39%。 |
| 字节与双包随后，长证明移入附录 | §4.2 报告四个可逆目标的状态数位宽，§5 给同总数记录和证明思路，附录 B 完成两个命题的独立论证。 |
| 用实测回答固定轨迹问题 | §6 表 2–3 呈现两个规模的总误差降幅、消息开销与更高带宽的强对照。附录 F 表 5 分列种子，保留复本反例和精度限制。 |

修订稿正文 7 页，声明和参考文献第 8 页，附录第 9–16 页。D03-A 与 D04-A 均已落实。复现记录、版本摘要和后续审查范围见[审查记录](research_audit.md)。

## D05 · 已采用的题目

**The Fundamental Limits of Variance Reduction in Score Centering**

**得分中心化中方差缩减的基本极限**

题目中的两个极限分别对应定理 1 的两类可用信息。更名后、改写引言前的稿件见提交 `6ff9700`。

<a id="d06"></a>
## D06 · 引言怎样提出极限问题

**作者选定 A，已实施。** [中文第 1–2 页](paper_zh.pdf) · [英文第 1 页](paper.pdf) · [核查结果](research_audit.md)

| 位置 | 读者读到的论证 |
|---|---|
| [中文第 1–3 段](paper_zh.tex#L80) · [英文](paper.tex#L51) | 恒定正奖励引出漂移。独立辅助抽样给出无偏校正。固定轨迹等条件后，方差按参数求和，等于无偏估计的期望平方误差。 |
| [第 4–5 段](paper_zh.tex#L86) · [英文](paper.tex#L57) | 可用信息从编号增加到命中标签之间的概率比。A 重复时，样本均值给它的权重是 B 的两倍。若五个标签等概率，条件平均给每项 1/5。 |
| [第 6–7 段](paper_zh.tex#L90) · [英文](paper.tex#L61) | 说明无偏性和矩条件。仅编号时直接平均最优。给定各位置的命中集合，所有合格规则的条件均值都相同。其方差给出下界，精确传输概率比即可达到。 |
| [第 8–9 段](paper_zh.tex#L94) · [英文](paper.tex#L65) | 同样的 12 字节，C23 缩小样本均值与下界的差距。报告 144 个留出题组的总重建误差降幅。最后指出已知两包同分布时的最优性边界。 |

### 原候选与试读稿

保留恒定正回报的思想实验和独立抽样的动机。三个方案都把方差限定在主轨迹、更新系数和模型固定后，并在引言交代无偏性、可用信息和可达性。选项决定读者先看到哪一步。

| 方案 | 拟放在第二段之后的核心问题 | 优势与代价 | 对应证据 |
|---|---|---|---|
| **A · 从两种信息出发，已选** | 同一批辅助样本，只记录编号时，样本均值还能改进吗？若能保留命中项之间的概率比，最小方差会降低多少？ | 直接引出两个可达极限，顺接重复的 A。需在这里说明概率比从何而来。 | §2 末段与定理 1，C25–C26 |
| B · 从跨位置抵消出发 | 不同位置共同更新一套参数。只要求最终梯度无偏，能否联合处理所有位置，让各处的误差彼此抵消，突破逐位置的极限？ | 突出整条轨迹上联合估计的强度。需提前解释各行独立可变与共享模型参数的区别。 | 式 (2)–(4)、定理 1、附录 A |
| C · 从两种降幅出发 | 同样抽六次，同样在可改善部分消除 23/24，为什么一个二元例子的总误差下降 77.86%，另一个只下降 2.39%？ | 让读者先看到极限随分布变化。需提前介绍二元标量任务和两个分母，避免与模型实测混读。 | 式 (11)、附录 A，C27–C28 |

### A 的中文试读段落，供追溯

接在现稿介绍独立辅助抽样之后，替换第二段末句和加粗问题。

> 固定采样分布、学习器参数、生成的回答和各位置的更新权重，精确的得分中心化梯度随之确定。只换一批辅助 token，估计出的梯度仍可能变化。我们把各参数上由这一步引入的方差相加。对无偏估计，这个和恰好等于估计梯度与精确梯度之间的期望平方距离。
>
> 设想同一批辅助样本有两种用法。学习器读到日志时，可能只剩下抽中的 token 编号。采样器写入日志时，还能用这些 token 的 logits 算出它们之间的概率比。若唯一增加的信息就是这些比值，无偏估计器能把方差进一步降低多少？

承接六抽例子，点明下界及等号。

> 我们要求同一规则对各位置严格正采样分布的任意组合都给出无偏的整组梯度估计，并具有有限二阶矩和一致有界的计数条件均值。只知道编号时，直接取样本平均已经达到最小方差。若还能使用命中项之间的概率比，就可以固定出现过哪些 token，对各种可能的出现次数按条件概率求平均。
>
> 这个平均值仍会随命中集合变化。换一种算法，能否把这部分波动也降下来？我们证明，即使允许联合处理所有位置，给定各位置的命中集合后，每个合格估计器也必须具有同一个条件均值。因此，这个均值的方差是它们共同的下界。允许精确传输概率比时，直接计算这个均值就能达到下界。

随后再引出每位置 12 字节的构造。

> 概率比可以连续变化，精确传输它们可能需要任意多位。若每个位置只用六抽基线的 12 字节，我们能离这个极限多近？把原始计数与独立重抽的 23 份条件计数一起取平均，就能把样本均值与理论下界之间的方差差距缩小 23/24。在 Qwen3-1.7B 的三个固定快照、144 个留出题组上，相对六抽基线，全参数梯度重建的总均方误差下降了 45.31%。

双包结果可用一句话引向第 5 节。若已知两条记录来自同一未知分布，估计器可以利用这一额外约束。在本文的条件重抽机制下，单包具有的统一最优无偏性此时会失效。详述时保留定理 4 的样本数、层数和非常量线性目标条件。

### 验收条件

第一段的正回报用于说明漂移。实验中的恒奖题组使用组内中心化，更新系数为零。第 1 页应能回答方差对什么取、两种规则各自能读取什么、下界何时可达，以及 23/24 与实测 45.31% 各自的分母。定理 1 的下界取决于可用信息，96 位的码长结果还取决于指定的恢复目标和消息生成机制。若采用提案，联动核查摘要首句和第 7 节结论。

## D11

**0.3 · 采样出票机与跳伞示意，待作者审图。** [英文图](figures/figure_1_descent.pdf) · [中文图](figures/figure_1_descent_zh.pdf) · [可编辑 SVG](figures/figure_1_descent.svg) · [图注](paper_zh.tex#L92)

作者确认引言先说清降噪与下界的直觉，随后由正文证明，最后通过真实模型检验。在此基础上按要求以黄山松、跳伞者和云层替代定量曲线。B 幅的高度和水平距离只表示动作顺序与方差变化趋势。A 幅对齐五种算术符号和各自成为重复项的条件概率。排版参考本地 figures4papers 的 VIGIL 概念图与 Dispersion 动机图。

引言保留「重复的是谁」和「还抽到了谁」两层问题，§2 补上六抽计数条件律、加号权重算例与完整梯度增量。§4.1 解释独立重抽，§6 以固定轨迹测量总误差，§7 回到集合变化。数字、公式及 AI 披露核对见[本轮审查](research_audit.md)。从仓库根目录运行 `python -B projects/generalized-score-centering/writing/figures/figure_1_redraws.py` 可使用已存素材重建图面。

### 早期分镜 · 理论曲线

以下记录留作版式沿革。当前稿使用上方的山松跳伞示意。

**What Can Relative Probabilities Buy Us?** Six auxiliary draws yield five distinct tokens in this example. The sampler uses their relative probabilities to redraw the counts while keeping the token set fixed. One 12-byte message per position and replica preserves the original histogram and its sum with 23 redraws. **(a)** Under Theorem 1, variation across token sets determines the variance floor $R_B$. The six-draw mean lies $R_W$ above it. **(b)** On a fixed trajectory, averaging the original histogram with $k$ independent conditional redraws gives gradient variance $R_B+R_W/(1+k)$ (Corollary 2). The curve illustrates the case $R_W>0$.

**相对概率究竟能够带来什么？** 图中六次辅助抽样命中了五种符号。采样端保留这些符号，利用它们的相对概率重新抽取各自的出现次数。每个位置、每份复本只需一张 12 字节的票，就能读出原始计数及其与 23 份重抽计数之和。**(a)** 在定理 1 的信息和无偏条件下，命中集合之间的差异给出方差下界 $R_B$。六抽均值与下界相差 $R_W$。**(b)** 固定轨迹后，把原始计数和 $k$ 份独立条件重抽的计数取平均，所得梯度估计的方差为 $R_B+R_W/(1+k)$（推论 2）。图示 $R_W>0$ 的情形。

图面对应 C18、C25–C27。横轴为额外条件重抽次数。若 $R_W=0$，方差恒等于 $R_B$。在项目根目录运行 `python projects/generalized-score-centering/writing/figures/compose_figure_1_sampling_ticket.py` 可复现理论图。五个本地 Ideogram 图件保存在 `figures/ticket-art/`。历史实测候选使用独立输出名和 `--empirical` 参数。

本轮按正文的五符号算例精确枚举二项分布，核对全部 24 个方差系数及联合计数码长。中英文 PDF、灰度缩印和 SVG 图层已复核。正文接入时，引言、§4.1 和结论中的原图算例需要改为自足文字。实测数值在摘要、引言和 §6 的位置交作者决定。
