# 有限披露与精确赢家概率的独立数学审查

2026-12-17 北京时间 · EXP-002 v1.3 · 数学候选，交叉审查中。本文记录独立重证、推广和反例。v1.2 的运行口径见[旧冻结协议](../../v1.2/protocol_freeze.md)。本文中的新结论以显式观测假设为前提，论文采用另待独立复核。

## 1. 审查判定

| 对象 | 审查发现 |
|---|---|
| [可数模式定理 A](../../v1.2/winner_channel.md) | 在隐藏新抽样随机性、每行有开集、**联合**规则可数且逐表无偏时通过推导核查。下界只需存在一个稠密集，在其上冻结的策略仍有正确的一阶导数。仅仅输出有限字母不足以推出这个条件。 |
| [随机一位定理 B](../../v1.2/winner_channel.md) | 原命题的宽尾支持、隐藏时钟、逐编号状态与独立私币足以得到常数阶。边际方差降低无法保证每个整组方向改善。若精确赢家概率不可用，需重新核算实现偏差。 |
| [稀有尾 §6.9](../../v1.2/rare_tail_bounds.md) | 旧证明要求单行与整数倒数上限。下文给出任意上限、多行自适应预算的候选首项。概率有强制正下界时出现另一系数，直接套用原公式会失效。 |
| [固定包](../../v1.2/conditional_packet.md) | 原始 23 份 IID 条件模拟的全向量公式成立。分层模拟用同样的 96 位容量、原始六次抽样及相同次数的条件模拟，理论上能再降低任意投影的条件风险。其方差公式与独立版有别。 |
| [点名查询](../../v1.2/query_width.md) | 固定候选向量、确定性最坏路径、行间直积容量约束下，两端填充与逐次保持中间质量的论证成立。仅约束平均错误概率时需要其他下界。 |

首要实验边界是采样器能否仅在中奖时看到相应概率，是否可全行重放，以及行为律在给定主记录后能否按行独立变化。以下界定的是受限信息的统计代价。固定一张已知且可免费重放的行为表时，最优风险为零。

## 2. 记号及主结果

已知有限个前缀的主日志、学习器、奖励和全部向量表。相同条件行为律且可共享观测的前缀先合并。第 $h$ 行的未知尾总概率为 $\beta_h\in(0,1]$，条件概率 $x_h$ 属于截断单纯形

$$
 \mathcal X_t=\{x\in\mathbb R^M:\ {\textstyle\sum_i}x_i=1,\ 0\le x_i\le t\},
 \qquad 1/M<t\le1,\quad M\ge2.
$$

允许只取其相对内部。各行独立可变。已知部分扣除后，目标、误差及单行几何量为

$$
 G=\sum_h a_h\beta_h\mu_h,\quad
 \mu(x)=\sum_i x_i s_i,\quad
 R=\sup_x E_x\|\widehat G-G\|^2,\quad
 V=\max_{x\in\mathcal X_t}\sum_i x_i\|s_i-\mu(x)\|^2.
$$

分数 $s_i$ 属于任意有限维实内积空间，其方向和尺度完全任意。这里以 $R^u$ 表示在每张可行表上都无偏的估计器的最小最坏风险。每次调用先选行，再独立抽该行赢家。头部标签及概率对未知参数无额外信息。尾部命中概率为 $\beta$，命中后编号服从 $x$。调度可依过去回复和独立随机带逐次调整，逐路径总调用至多 $B\ge1$。时钟和产生新赢家的随机带隐藏。协议按完整行抽样计价。条件尾抽取、点名、其他重放和共享随机时钟分别改变信息集合。

**结论 A，联合可数披露。** 额外信号的联合规则满足 §3 的条件时，

$$
 R^u_{\rm count}=B^{-1}\Big(\sum_h |a_h|\sqrt{\beta_h V_h}\Big)^2. \tag{1}
$$

**结论 P，精确赢家概率。** 调用给出赢家与其真实概率，允许任何后处理。定义

$$
 W_t=
 \begin{cases}
 V,&t\ge 1/(M-1),\\[3pt]
 (t-r)^2\displaystyle\max_{\omega\in\Delta_M}\min_c
 \sum_{j=1}^M\frac{\omega_j(1-\omega_j)}{r+(t-r)\omega_j}\,\|s_j-c\|^2,
 &1/M<t<1/(M-1),\quad r=1-(M-1)t .
 \end{cases} \tag{2}
$$

记 $c_h^*=|a_h|\sqrt{\beta_h W_h}$、$L_h\sim\operatorname{Bin}(B-1,\beta_h)$，

$$
 d_h=E[(1+L_h)^2\mathbf1_{L_h>0}]
 =1-(1-\beta_h)^{B-1}+3(B-1)\beta_h+(B-1)(B-2)\beta_h^2.
$$

若 $t_h\ge1/(M_h-1)$，取 $K_h=4$（$1/t_h$ 整数）或 $16$（其他），$\Gamma_h=(1+K_h\sqrt{d_h})^2$。若 $t_h<1/(M_h-1)$，取 $\Gamma_h=(\sqrt{1+(B-1)\beta_h}+\sqrt{2d_h})^2$。有如下非渐近夹逼

$$
 \inf_{\substack{m_h\ge0\\\sum_h m_h\le B}}
 \sum_h (c_h^*)^2\left(\frac{1}{m_h\Gamma_h}-\beta_h\right)_+
 \ \le R^u_P\le\ \frac{\big(\sum_h c_h^*\big)^2}{B}. \tag{3}
$$

零贡献行预先删除，正贡献行的 $m_h=0$ 按无穷处理。左侧也至少为

$$
 \frac1B\left(\sum_h c_h^*\sqrt{(\Gamma_h^{-1}-B\beta_h)_+}\right)^2. \tag{4}
$$

因此只要 $\Lambda=B\max_h\beta_h\to0$，且 $\sum_h c_h^*>0$，有

$$
 R^u_P=\big[1+O(\sqrt{\Lambda})\big]\,
 B^{-1}\Big(\sum_h|a_h|\sqrt{\beta_h W_h}\Big)^2. \tag{5}
$$

误差阶与表长、维数、行数、各行概率比、严格正底和梯度夹角无关。式 (3) 对预先指定每行最多 $b_h$ 次的协议仍给下界，此时 $L_h$ 的试次数可改为 $b_h-1$，且 $m_h\le b_h$。达到右侧的随机分配适用于只有总调用上限的设定。实际每行固定调用数时，独立应用单行的达到策略。式 (4) 在许多实际参数下可退为零，应计算数值再引用。这里的首项是小 $\Lambda$ 结果。

**可偏附带结论。** 令 $r_G$ 为整个可行目标集合最小包围球半径。包含全部自适应策略时，精确 P 的可偏风险在 $(1-\max_h\beta_h)^B r_G^2$ 和 $r_G^2$ 之间。上界取球心。无尾命中路径对所有表同律，概率至少为上述因子，在该条件下取输出均值并用 Jensen 得下界。这一半径保留跨行相长与相消。逐行单独计算半径后平方求和一般无法恢复它。

## 3. 联合可数披露的精确值及边界

将所有参数相关的附加规则视作一棵有限深度的随机策略树。固定一条可能的行与编号路径，冻结模式必须确定其余模拟核，包括依赖历史的选择、消息与输出。所有可能路径的核作为整体只取可数种值。等价的充分条件是抽样随机性独立且隐藏，模式固定以后，其他变量可由只读既有编号、选行与独立随机带的策略生成。有限字母、每条回复单独有若干选项、或最后只存一位，均不足以单独保证联合规则可数。用精确概率去和私有连续均匀数比较时，即使只传一位，伯努利核也有不可数多种。

### 3.1 下界

删去已确定项、确定坐标与常量行。仅考虑最坏风险有限的估计器。固定一个在某正内点用到的模式，路径的参数依赖只剩至多 $B$ 个抽样因子的乘积。正内点间可行路径相同，似然比在每一对固定内点间有界。积分掉模拟核后，冻结模式的输出均值在行内仿射坐标中是次数至多 $B$ 的向量多项式。若与目标不恒等，其满足无偏等式的集合被某个非零标量多项式的零集包含。所有这样的坏集合合并仍是零测集。因此在稠密内点上，实际模式冻结后仍在整个内域无偏。

在任一这样的点，令 $m_h$ 为该策略实际期望访问数。对行内任意零和方向 $u_h$，得分是历次尾命中的 $u_{hI}/x_{hI}$ 之和，各增量给定过去均值为零，信息为 $\sum_h m_h\beta_h\sum_i u_{hi}^2/x_{hi}$。未访问的非恒定有效行与该模式的全域无偏矛盾。对单位输出方向 $v$ 取

$$
 u_{hi}=a_h x_{hi}\langle v,s_{hi}-\mu_h\rangle/m_h.
$$

均值投影的方向导数等于该信息。对得分与中心化估计作 Cauchy–Schwarz，并在一组正交基上求和，得到

$$
 E_x\|\widehat G-G\|^2\ge
 \sum_h a_h^2\beta_h\operatorname{Var}_{x_h}(s_h)/m_h
 \ge B^{-1}\Big(\sum_h |a_h|\sqrt{\beta_h\operatorname{Var}_{x_h}(s_h)}\Big)^2.
$$

稠密内点可同时逼近各行方差最大点，故得 (1) 的下界。此处仅对冻结后的多项式求导，整个带分档算法无需在分档边界可微。

### 3.2 达到

任一方差最大点 $x^*$ 令 $c=\mu(x^*)$。方差沿 $x^*$ 至任意可行点的单侧导数非正，因此 $\sum_i x_i\|s_i-c\|^2\le V$。这一中心同时证明了 $V=\min_c\max_x\sum_i x_i\|s_i-c\|^2$。每次以 $p_h\propto |a_h|\sqrt{\beta_h V_h}$ 独立选行，输出

$$
 \sum_j a_j\beta_j c_j+\frac{a_h}{p_h}\mathbf1_{\mathrm{tail}}(s_{hI}-c_h).
$$

均值正好是目标，随机项的二阶矩至多 $\sum_h a_h^2\beta_h V_h/p_h$。取 $B$ 次独立平均达到 (1)，即使预算小于行数也有效。硬预算按每条路径执行。条件尾抽取需将 $\sqrt{\beta_h}$ 替换为 $\beta_h$。

### 3.3 三个必要边界

- 单次二元赢家返回其精确概率时，任一尾编号都给出整个条件律。若 $\beta=1$，风险为零。固定两张已知候选表上，即使用有限消息也可如此。连续内域与联合可数规则缺一不可。
- 允许概率分档存在宽度 $\Delta$ 的偏差时，只发送二元参数所在档的中点即可将最坏 MSE 压至 $\Delta^2/4$。固定有限随机种子的实现仍应报告偏差，精确无偏下界无法自动覆盖容差协议。
- 行参数若联动，例如两行行为律被强制相同，分数表相同，系数恰为 $+1,-1$，总目标恒为零。把两行视作可独立变化会得到错误的正下界。

### 3.4 对有界偏差的定量检查

沿某一满足同一完整披露模式的网格方向，在中心左右各有 $d=\lceil B/2\rceil$ 个步长 $\eta$ 的邻点。若这些点上偏差范数均至多 $\epsilon$，冻结模式下中心处均值方向导数与目标之差至多

$$
 \frac{2\epsilon}{\eta}\sum_{j=1}^d
 \frac{\binom{2d}{d-j}}{j\binom{2d}d}.
$$

这是对次数至多 $2d$ 的偏差多项式使用中心 Lagrange 导数权重。网格过密时 $1/\eta$ 会使结果失去数值意义。单个浮点表不能当作连续内域。

## 4. 精确 P 的一次尾命中极值

令 $f_i(x_i)$ 为尾命中后可以计算的向量，$c_0$ 为预设中心。考虑

$$
 c_0+\sum_i x_i f_i(x_i)=\mu(x)\quad(\forall x),\qquad
 \inf_{c_0,f}\sup_x\sum_i x_i\|f_i(x_i)\|^2. \tag{6}
$$

此处 $x_i$ 由 $q_i/\beta$ 获得。宽尾用 §3.2 的 $f_i=s_i-c$ 达到 $V$。下面证明窄尾达到 (2) 并给出精确值。宽尾的最优性由 §6 的一次命中对偶给出。

### 4.1 窄尾的有限凸优化与对偶

当 $1/M<t<1/(M-1)$ 时，记 $r=1-(M-1)t>0,\ \Delta=t-r=Mt-1$。每个坐标至少为 $r$，闭包仅有 $M$ 个顶点 $x^{(j)}$，其第 $j$ 项为 $r$，其余项为 $t$。置 $u_i=f_i(t),v_i=f_i(r)$。在全部顶点满足 (6) 等价于存在共同向量 $c$ 使

$$
 r v_i-t u_i=\Delta(c-s_i),\qquad
 c_0=t\sum_i(s_i-u_i)-\Delta c .
$$

把 $x_i f_i(x_i)$ 在这两端做仿射插值，(6) 在全域自动成立。$\|x_i f_i(x_i)\|^2/x_i$ 是凸的二次透视函数，最坏二阶矩在顶点取得。因此在闭包上，(6) 的精确值是上述线性约束下最小化 $\max_j (r\|v_j\|^2+t\sum_{i\ne j}\|u_i\|^2)$。上确界的凸规划有严格可行的上界变量。用概率向量 $\omega$ 对这些不等式取对偶，给定 $\omega$ 的代价可分解成

$$
 \sum_i \big(r\omega_i\|v_i\|^2+t(1-\omega_i)\|u_i\|^2\big).
$$

逐坐标完成平方，约束下最小值为 $\Delta^2\sum_i A_i\|s_i-c\|^2$，其中 $A_i=\omega_i(1-\omega_i)/(r+\Delta\omega_i)$，端点为零。再优化 $c$ 即 (2)。有界目标的下水平集控制所有 $u_i,v_i,c$，原问题达到。对偶最优值可用内点 $\omega$ 任意逼近。只允许严格内点的情形由 §5 的正底处理给出相同下界。

### 4.2 所有行的硬预算上界

每行选择 (6) 的实现。以 $p_h\propto c_h^*$ 随机选行，输出

$$
 \sum_j a_j\beta_j c_{0,j}+
 \frac{a_h}{p_h}\mathbf1_{\rm tail} f_{hI}(x_{hI}).
$$

随机项二阶矩至多 $\sum_h a_h^2\beta_h W_h/p_h$。独立平均 $B$ 次给出 (3) 右端。由 Jensen，所有行还有 $\|\mu(x)-c_0\|^2\le W$，这个界会控制下界中要扣掉的先验方差。

### 4.3 分界的可检验例子

令 $s_i=e_i$，也可减去任意共同向量。此时 $V=1-1/M$。窄尾的对偶目标是 $\omega$ 的凹函数（线性代价的下确界），又在坐标置换下不变，故均匀 $\omega$ 达到最大值。代入得

$$
 \frac{W_t}{V}=\frac{(t-r)^2(M-1)}{(M-1)r+t}.
$$

$M=3,t=2/5,r=1/5$ 时该比值为 $1/10$。$t\downarrow1/M$ 时比值趋零，$t\uparrow1/(M-1)$ 时趋一。对单行二元尾，$W_t=(2t-1)^2\|s_1-s_2\|^2/4$。任一尾命中已知整个条件律，设 $p_0=(1-\beta)^B$，精确无偏最坏风险为 $\beta^2 W_t p_0/(1-p_0)$。零命中输出目标中点，命中时按 $1/(1-p_0)$ 放大相对中点的位移即可达到。条件 Jensen 与两端极限给出下界。此例也说明 $B\beta$ 大时首项不再适用。

## 5. 全局自适应下界的共同步骤

省略行标。为一张表建立一个先验和一个向量随机变量 $Z$，满足 $E Z=0$、$E\langle Z,\mu\rangle=\sqrt W$。允许 $Z$ 还依赖生成表的潜变量。令 $Y_\ell$ 为给定 $x$ 下 $\ell$ 次独立**条件尾**命中，每次仅记录 $(i,x_i)$，定义

$$
 J_\ell=E\|E[Z\mid Y_\ell]\|^2.
$$

§6、§7 分别构造宽、窄尾见证。下述步骤仅需 $E J_{1+L}\le\Gamma$，其中 $L\sim\operatorname{Bin}(B-1,\beta)$ 独立，允许通过先验序列逼近。这里 $J_\ell$ 已经是非随机数。

### 5.1 严格正性、边界及一行首次命中

对于闭包上的任意见证，先将真实输入换成 $x^\epsilon=(1-\epsilon)x+\epsilon\mathbf1/M$。有 $E\langle Z,\mu(x^\epsilon)\rangle=(1-\epsilon)\sqrt W$。额外揭示每次是否取自均匀项。若 $\ell$ 次都避开均匀项，实际回复可从 $Y_\ell$ 生成。其余情形额外揭示全部潜变量。因此

$$
 J_\ell^\epsilon\le J_\ell+\ell\epsilon E\|Z\|^2 .
$$

先固定问题与见证，在有限 $B$ 下令 $\epsilon\downarrow0$，最后才取见证逼近及问题序列极限。这一步无需假定估计器对概率值连续。

各行独立放置各自先验。对任一自适应算法，记完整可见交互记录为 $Y$，含其独立随机带。记 $m_h$ 为该先验下第 $h$ 行期望调用数，$P_h$ 为至少一次命中该行尾部的概率。首次命中时刻与是否发生均独立于该行潜变量。命中前该行只提供与 $x_h$ 无关的头部回复或未调用。故 $P_h\le\beta_h m_h$，未命中时 $E[Z_h\mid Y]=0$。

在首次命中后，给估计器更多信息。给它其他所有行的潜变量与随机模拟带，并预生成该行未来 $B-1$ 次完整调用。首次成功的编号和条件概率、预生成记录足以模拟任意后续访问，包括按披露概率决定是否继续。未来尾命中数为独立的 $L_h$。头部及这些命中的时间位置无附加信息。于是

$$
 E\|D_h\|^2\le\beta_h m_h E J^\epsilon_{1+L_h},\qquad D_h=E[Z_h\mid Y]. \tag{7}
$$

额外信息按行分别用来上界投影范数。实际用于下一步正交性的仍是同一份原交互记录。

### 5.2 正交投影与扣减先验方差

给定过去与随机带，下一次动作只由已见记录决定。新回复仅依赖被选行的潜变量及独立新抽样。由条件独立归纳，给定完整 $Y$ 后各行潜变量仍条件独立。因而任意两行上中心化向量函数的后验均值在 $L^2$ 中正交。该结论允许两张分数表的梯度方向完全共线。

令 $\mathcal H_h$ 为所有第 $h$ 行中心化向量函数的后验均值的闭线性张成，$T=\widehat G-E\widehat G$，$U_h=a_h\beta_h(\mu_h-E\mu_h)$。逐配置无偏给出

$$
 E\langle T,D_h\rangle=E\langle T,Z_h\rangle
 =(1-\epsilon)a_h\beta_h\sqrt{W_h}.
$$

取 $U_h$ 自身为另一个测试函数，$E\langle T,E[U_h\mid Y]\rangle=E\|U_h\|^2$ 且后验均值二阶矩不超过右端。故 $\mathcal H_h$ 上的投影平方范数至少是下列两数的最大值

$$
 E\|U_h\|^2,\qquad
 \frac{(1-\epsilon)^2 a_h^2\beta_h W_h}{m_h E J^\epsilon_{1+L_h}} .
$$

再由 Bessel，$E\|T\|^2$ 至少为各行该最大值之和。减掉目标方差 $\sum_h E\|U_h\|^2$ 即得平均恢复风险的下界。使用 §4.2 的 $E\|U_h\|^2\le a_h^2\beta_h^2 W_h$，取非负部分，令 $\epsilon\downarrow0$ 并在紧的期望调用数单纯形上取收敛子列，即得 (3)。若 $m_h$ 极限为零而贡献非零，则相应风险下界发散。由 $m_h\le B$ 及 Cauchy–Schwarz 得 (4)。

## 6. Independent finite verification

`disclosure_verify.py` uses only Python's standard library and `fractions.Fraction`. It checks three standard-basis narrow-tail cases, three binary-tail zero-hit cases, and an exact three-token conditional-packet example. The packet test verifies

`Cov(Z) - Cov(packet) = L/(L+1) E[Cov(Z | S)]`

in trace form, with support probabilities summing to one and no increase in trace risk. Run it with `python -B disclosure_verify.py`. The receipt is `disclosure_verify.json` and reports `status: PASS`. This is a finite arithmetic certificate. It does not establish the full adaptive lower bound or the hardware implementation.

## 7. Proof-scope warnings

The countable-mode hypothesis is substantive. A finite message alphabet does not imply it. A sender can emit one bit `1{U < x_i}` using a fresh continuous private uniform `U`; the alphabet is binary, but its conditional kernel varies continuously with the unknown probability. The polynomial-continuation lower bound in Conclusion A does not apply to this protocol. A protocol that reads exact probabilities and uses them to draw such private thresholds must therefore be analyzed separately, or discretized with an explicit bias and finite-mode error bound.

The finite receipt is intentionally weaker than a proof of the adaptive non-asymptotic constants in (3)--(5). Those constants remain research candidates until an independent derivation covers stopping, probability-dependent policies, and the exact query budget.

An exact-probability interface also defeats any unrestricted finite-message lower bound in small supports. With a binary tail and one call, a hit on action 1 that returns `q_1=theta` lets the decoder output `1-theta`; a hit on action 2 returns `q_2=1-theta` and the decoder outputs `q_2`. The conditional mean is recovered with zero error. The generic finite-disclosure claims therefore require either a fixed finite probability dictionary, a black-box restriction that forbids inferring unseen coordinates, or a finite-candidate family whose full side information is explicitly charged.
