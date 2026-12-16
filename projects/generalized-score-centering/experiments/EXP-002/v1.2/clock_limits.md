# 公开时钟且只传赢家编号时，最坏风险会严格更高

2026-12-16 · 路线一数学补充，待独立复审。与 [联合接口的精确常数](race_constant.md)、[定长时钟消息](clock_packet.md) 使用同一固定前缀目标。以下按辅助调用行数比较。§5 另给同载荷、多次调用的反例。

## 1. 主张与适用范围

设 $0<x<1$ 固定，$p,q$ 为 $M$ 个动作上的正概率表，$p$ 已知，$\mathrm{TV}(p,q)\le x$。给定 $\|s_i\|\le1$ 的向量表，目标 $\mu_q=\sum_i q_i s_i$。一次辅助调用独立生成整行标准指数 $E$，赢家 $X=\arg\min E_i/q_i$。用 $n$ 行估计，风险取估计策略下确界、再对所有合法 $q,s$ 取均方误差上确界。

- G 给 $E,X$。J 还给准确赢家概率 $q_X$。
- $G_K$ 给 $E,X$ 和一个至多 $K$ 状态的逐行辅助符号。编码可依赖 $X,q_X,E,p,s$，可用独立于全部隐藏类别的随机带，甚至允许使用全部公开时钟和已公开的前序答复。给定这些资料和当前赢家 $X$，在所有相容的 $q_X$ 上至多有 $K$ 种附加回复。必须使用全部 $n$ 行，不可读完额外时钟后挑选提交的行。$G_1=G$。多行隐藏状态、其他未知概率、可跨行压缩的原始赢家概率以及按时钟重新给不同赢家分配不等数目副码，需要另行分析。

**定理。** 取 $n\to\infty,\ n\max p_i\to0$。对允许偏差和逐表无偏两种风险，
$$
 \boxed{\liminf nR_G\ge
  x+\frac{x(1-x)}{1-c_R(x)x(1-x)}
  >x(2-x),\qquad c_R(x)=\frac{1-1/R}{(1+\sqrt{Rx})^2},\quad R>1.}\tag{1}
$$
这里 $R>1$ 是自由的倍率，风险用带下标的 $R_G$ 表示。另对任意固定正整数 $K$，
$$
 \boxed{\liminf nR_{G_K}>x(2-x).}\tag{2}
$$
$G_K$ 的严格差距允许依赖 $K,x$，本证明对大型 $K$ 的量化很弱。下界可只用 $p$ 均值为零的标量分数。若逐表无偏，(1)、(2) 对固定 $n\ge1$、$\max p_i\to0$ 仍成立，且 $\liminf nR_J^{\rm ub}\ge x(2-x)$。在原 $n\to\infty$ 条件下，J 达到 $x(2-x)$。因此每赢家额外状态数 $K_n\to\infty$ 是本类逐行码字达到 J 最坏首项的必要条件。充分性见[定长时钟消息 §3](clock_packet.md)。

例取 $x=1/4,R=4$，G 下界是 $439/988$，约 0.44433，J 首项为 $7/16=0.4375$。这解决了两个信息模型能否同常数的问题。它没有给出 G 的精确最优常数，亦未断定某个固定 24 或 32 位方案优于全部 G 方案。

## 2. 随机置换块使全部行归结为一行信息

### 2.1 预先归一化的困难表

先固定有限个不同正倍率 $z_j$，正有理权重 $\pi_j$，满足 $\sum\pi_j=\sum \pi_j z_j=1$，$\sum\pi_j(z_j-1)_+=v<x$。固定一个实向量 $d$，$\sum d_j=0$，$A=\sum z_jd_j>0$。令 $a_j=d_j/\pi_j$。以下先取小原子极限，然后才令这些固定常量趋近端点。

选偶数 $D$ 为各 $\pi_j$ 分母公倍数的倍数。把 $p$ 按累积质量越过 $i/H$ 的地方切成 $H$ 个非空包，$H$ 是 $D$ 的倍数，$n/H\to0,\ H\max p_i\to0$。任何包 $b$ 的参考质量 $P_b=(1+o(1))/H$ 一致成立。将包分成每块 $D$ 个的独立块，每块给一半包分数 $\sigma_b=+1$、另一半 $-1$。类别 $j$ 的包行为质量精确为 $z_j/H$，包内按已知参考条件律分摊。每块中类别 $j$ 必须有 $D\pi_j$ 个。每个实现严格归一，TV 为 $v+o(1)$。若要求 $p$ 均值为零，减去 $o(1)$ 的已知均值再除以 $1+o(1)$，下界仅有趋于 1 的乘数。包内时钟可缩并成一个单位速率指数，给定包时钟可恢复包内各时钟和包内赢家，均无需该包的真实质量。因而 $q_X$ 等价于赢家包类别。[分包计算](race_constant.md)

对每个块内所有相容类别置换 $J_b$，按以下分布独立抽取，实参数 $\theta$ 在零附近。
$$
 \mathbb P_\theta\{(J_b)\}\propto
 \exp\Big(\theta\sum_{b\ {\rm in\ block}}\sigma_b a_{J_b}\Big).
$$
记 $c_D=D/(D-1)$。在零点一个包类别为 $j$ 的边缘对数概率导数是 $c_D\sigma_b a_j$。因为给定它，其他包的平均 $a$ 为 $-a_j/(D-1)$，其余分数和为 $-\sigma_b$。设 $\mu$ 为这张随机表的定值目标，$g(\theta)=E_\theta\mu$，则
$$
 g'(0)=c_D A,\qquad
 \operatorname{Var}_\theta(\mu)\le D/H=o(1/n). \tag{3}
$$
第二式由每块总质量 $D/H$ 及块独立性成立。每个完整抽样表都在生成时钟之前固定。

### 2.2 很少的行能重复探到同一块

预先给出全部公开时钟，令 $U_b=H E_b$，其中 $E_b=\min_{i\in b}E_i P_b/p_i$ 是单位速率的聚合包时钟。取 $K_0=z_{\max}/z_{\min}$。每行只有
$$
 \mathcal C=\{b:U_b\le K_0\min_i U_i\}
$$
内的包可能获胜。集合仅依赖与参数无关的资料。给定最小时钟 $m\sim\operatorname{Exp}(1)$，候选数减 1 服从 $\operatorname{Bin}(H-1,1-\exp[-(K_0-1)m/H])$。故对每个固定的 $K_0$，候选数的任意固定阶矩一致有界，条件于大小后包编号均匀无放回。

若一行内重复探到同块，或本行候选块与其他行的候选块相交，将该行标为冲突。所有冲突行候选总数的期望是 $O_{D,K_0}((n+n^2)/H)=o(n)$。具体地，给定某行候选个数 $m_1$，内部碰撞概率至多 $\binom{m_1}2(D-1)/(H-1)$，与另一行 $m_2$ 个候选碰撞的概率至多 $m_1 m_2 D/H$。乘 $m_1$ 并用上述矩界求和即可。

加强观测，给出所有冲突行触及的块的完整类别。每块的对数似然导数绝对值至多 $2D\max|a_j|$，因此只增加 $o(n)$ 的 Fisher 信息上界。给定全部公开噪声，其余行的每个候选来自自己独占的一块，候选类别相互独立。若编码可读前序公开回复，按条件得分增量求和，每行的 Fisher 信息仍至多为给定公开时钟后最优 $K$ 状态映射的信息。可先公开所有辅助随机带，使映射确定。这些模拟随机带独立于隐藏置换。

### 2.3 一行的极限试验

固定 $D,z,\pi,d$，在 $\theta=0$。条件于候选位置，独占块的类别独立，分布为 $\pi$，各类别的得分为 $c_D\sigma a_j$。对一行取期望时，候选的符号趋于独立公平。包时钟位置在正半轴上趋于单位速率的 Poisson 过程。具体地，给定 $\min U_i=m$，除最低点外，$(m,K_0m]$ 内的个数由上述二项式趋于 $\operatorname{Pois}((K_0-1)m)$，给定个数后的位置密度正比于 $e^{-(u-m)/H}$，一致趋于均匀。候选符号从平衡池无放回选取，固定个数时趋于独立。只需候选区间即可确定赢家、所有可能的赢家类别及各自的条件似然。

给定时钟和赢家 $X$，任意 $K$ 元映射对赢家类别只产生一个有限划分。候选个数固定时，可能的获胜关系和类别划分都有限，信息值为有限和，概率为零的项直接删去。类别层面所有分配有正概率，故关系固定时可达集合在零点邻域不变。边界平分为连续时钟下的零概率事件。每行的得分绝对值至多 $2D\max|a_j|$ 乘候选数，前述矩界允许取期望极限。先截去候选数过多的行，再用有限个关系的连续性，上界也对 $|\theta|\le n^{-1/4}$ 一致。将用独立单包边缘构成的虚拟单行实验也定义在冲突情形。它的信息非负，而且与真实非冲突行的信息一致，因此在上界中可以去掉“无冲突”指示。

下文把单行得分除以 $c_D$，记极限单行最优信息为 $I_K$。则总 Fisher 信息上界为 $n(c_D^2 I_K+o(1))$。完整 J 对应 $I_J$。令 $\Sigma$ 为一行完整 J 的归一化得分，$w_j$ 为给定时钟和赢家后该赢家属于类别 $j$ 的条件概率，$\Sigma_j$ 为在该解释下的得分。条件得分等于完整得分的条件期望，因此
$$
 I_K=I_J-E\left[
 \min_{\text{至多 }K\text{ 个组}}
  \sum_{\text{组 }B}\ \min_{b\in\mathbb R}\ \sum_{j\in B}
                  w_j(\Sigma_j-b)^2\right]. \tag{4}
$$
这里条件信息的最大化允许按全部当前时钟和赢家选择最合适的划分。将其他公开行或历史也作为编码输入不能进一步提高该上界，因为其他非冲突行的隐藏类别独立。对于 G，方括号就是条件方差。

### 2.4 从信息到风险

$n\to\infty$ 时，在 $[-n^{-1/4},n^{-1/4}]$ 上给 $\theta$ 取缩放余弦平方先验，先验信息 $\pi^2\sqrt n=o(n)$。对联合得分 $S$ 的分部积分给 $E[(\widehat\mu-g)S]=Eg'$，边界先验密度为零。有限隐藏状态先验是指数族，条件观测由与参数无关的核产生，积分和求导可逐个状态进行。Cauchy–Schwarz 与 (3) 给
$$
 \liminf n E(\widehat\mu-g)^2\ge A^2/I_K,\qquad
 \liminf n R_{G_K}\ge A^2/I_K. \tag{5}
$$
第二步用 $L^2$ 三角不等式和 (3) 的 $o(1/n)$。若估计器逐表无偏，$E_\theta\widehat\mu=g(\theta)$，直接在零点对观测分布求导，得 $\operatorname{Var}_0(\widehat\mu)\ge g'(0)^2/\mathcal I(0)$。扣掉 $\operatorname{Var}_0\mu=o(1/n)$ 后结论也覆盖固定 $n$。整个构造中预先固定有限类别和 $D$，先作 $n/H\to0$ 极限，之后才让倍率和类别数进入所需极限。

## 3. 一行完整得分与 G 的严格下界

### 3.1 完整得分的条件公式

在 §2 的 Poisson 试验中令 $F(y)=\sum_{z_j\le y}\pi_j$，$a(y)=\sum_{z_j\le y}d_j/F(y)$，只在 $F>0$ 时定义。每个点自带公平符号 $\sigma$。若赢家解释为倍率 $z_j$，令 $T_j=U_X/z_j$。则
$$
 w_j\ \propto\ \pi_j\prod_{i\ne X} F(U_i/T_j),\qquad
 \Sigma_j=\sigma_X a_j+\sum_{i\ne X}\sigma_i a(U_i/T_j). \tag{6}
$$
因为每个其他点的类别仅受 $z_i\le U_i/T_j$ 限制。乘积与和只涉及有限个非平凡项。真实最小时刻 $T$ 为标准指数，赢家类别概率为 $\pi_j z_j$，二者独立。给定赢家和 $T$，其他点在 $U$ 轴上以 $F(U/T)$ 为强度的 Poisson 过程出现。把各类别按 $U\mapsto U/z_j$ 缩放，它们的速率为 $\pi_j z_j$，总和为 1，最早到达以后的各过程保留独立增量，因而得到此式。符号仍独立公平。记 $D_j=\sum_{i\le j}d_i,\ F_j=\sum_{i\le j}\pi_i$，按倍率由小到大排列。于是
$$
 I_J=E\Sigma^2=\sum_j z_j d_j^2/\pi_j+
 \sum_{j<j_{\max}}(z_{j+1}-z_j) D_j^2/F_j. \tag{7}
$$
第一项来自赢家，第二项由其他点积分并使用 $E T=1$。这是[精确 J 的信息常数](race_constant.md)的独立推导。

### 3.2 两个高倍率使 G 损失信息

取四种倍率 $\zeta,1,L,RL$，$R>1$，$L>R$，$0<\zeta<1/R$。正差由两种高倍率按 $\lambda,1-\lambda$ 分担，$0<\lambda<1$。
$$
 \pi_0=\frac v{1-\zeta},\qquad
 \pi_2=\frac{\lambda v}{L-1},\qquad
 \pi_3=\frac{(1-\lambda)v}{RL-1},\qquad
 \pi_1=1-\pi_0-\pi_2-\pi_3.
$$
对 $l,h>0$，取 $d_0=-l,d_2=\pi_2h/v,d_3=\pi_3h/v$，$d_1$ 补至和为零。可先取所有所需概率有理，再用连续性逼近。先让 $\zeta\downarrow0,L\uparrow\infty$，则
$$
 A\to l+h,\quad I_J\to h^2/v+l^2/[v(1-v)]. \tag{8}
$$
取 (4) 的 G 版本，只使用两个高倍率之间的损失。每份记录的条件方差至少 $w_2 w_3(\Sigma_2-\Sigma_3)^2/(w_2+w_3)$。对记录积分，等价于先限定真实赢家类别为 2，再乘 $w_3/(w_2+w_3)$，整体概率乘 $\pi_2L$。

条件于赢家类别 2 和最小时刻 $T$，数出区间 $(T/R,T)$ 内的其他点，记为 $N$。其均值为 $T(1-1/R)\pi_0$。对这些点，倍率 2 的解释下只可能是低类，倍率 3 的解释下可能是低类和普通类。归一化得分中各点的系数差为
$$
 b_L=d_0/\pi_0-(d_0+d_1)/(\pi_0+\pi_1)\ \longrightarrow\ -l/v.
$$
所有后验权重只取决于位置和赢家，与符号无关。对公平独立的符号积分得到 $(\Sigma_2-\Sigma_3)^2$ 的期望至少 $N b_L^2$。只要 $N\ge1$，由 (6) 每个 $F$ 比值均至少 1，其中至少一个为 $(\pi_0+\pi_1)/\pi_0$，故
$$
 w_3/w_2\ge\frac{\pi_3}{\pi_2}\frac{\pi_0+\pi_1}{\pi_0}
 \longrightarrow\frac{1-\lambda}{R\lambda v}.
$$
$N=0$ 时忽略贡献。因此
$$
 \liminf(I_J-I_1)\ge
 \lambda v\frac{1-\lambda}{1-\lambda+R\lambda v}
 (1-1/R)v(l/v)^2 .
$$
取 $\lambda=(1+\sqrt{Rv})^{-1}$ 即得 $c_R(v)l^2$。用 (5) 和 (8)，再对两个正方向优化，
$$
 \liminf nR_G\ge
 \sup_{h,l>0}\frac{(h+l)^2}{h^2/v+[1/(v(1-v))-c_R(v)]l^2}
 =v+\frac{v(1-v)}{1-c_R(v)v(1-v)} .
$$
令 $v\uparrow x$ 得 (1)。仅用 (7)–(8) 则同样给出 J 的下界，包括固定行数下的逐表无偏版本。

## 4. 为什么每个赢家固定 $K$ 个附加状态仍会损失信息

在 §3.2 中改用 $K+1$ 种高倍率 $z_{2+j}=2^j L,\ j=0,\ldots,K$，各承担 $v/(K+1)$ 的正差，故 $\pi_{2+j}=v/[(K+1)(2^j L-1)]$。在所有高倍率取 $d_i=\pi_i h/v$，低类和普通类照旧。固定 $K$，当 $\zeta\downarrow0,L\uparrow\infty$，(8) 仍成立。因为每个高类的赢家得分相同，上部区间宽度 $O_K(L)$ 乘累积方向平方 $O_K(1/L^2)$ 之和趋零。

考察真实赢家倍率为 $L$，真实 $T\in[1,2]$，且每个区间
$$
 [T/2^j,T/2^{j-1}),\qquad 1\le j\le K,
$$
都恰有一个其他点且其符号为正。取 $\zeta<2^{-K},L>2^K$。该事件概率至少
$$
 p_0=\frac v{K+1}(e^{-1}-e^{-2})e^{-2}
           (v/2)^K 2^{-K(K+1)/2}>0.
$$
因为给定 $T$ 后各区间是独立的 Poisson 计数，均值 $T\pi_0/2^j$，且每个点的符号独立公平。更早的点允许任意出现。给定赢家编号和时钟，上述所有高倍率都是相容解释，按 (6) 相对权重满足
$$
 \frac{w_{2+j}}{w_2}\ \ge\ \frac{\pi_{2+j}}{\pi_2}
       \ge2^{-K-1}\qquad (L\ge2).
$$
这只使用了较高倍率对落选时钟的限制更宽。对任何含零后验质量的类别，可从 (4) 中删去。

把赢家解释从 $2^{j-1}L$ 改成 $2^j L$ 时，赢家时刻从 $T/2^{j-1}$ 改为 $T/2^j$。赢家本身的得分不变。在 $U<T$ 的点中，恰有第 $j$ 个区间的正号点从只允许低类变为允许低类和普通类，得分增量趋于 $l/v$。$U<T/2^K$ 的点已满足真实解释下的 $U\ge\zeta T$，故在所有解释下一直只允许低类。$U\ge T$ 的点在所有解释下均已允许低类和普通类，各自归一化得分的绝对值为 $O_K(1/L)$。$U\ge 2^K LT$ 的点则得分为零。故给定上述事件和 $T$，由其余符号独立公平，晚到点造成的每一级总增量二阶矩至多 $O_K(1/L)$。由联合界，当 $L$ 足够大、$\zeta$ 足够小时，以至少 $p_0/2$ 的联合概率，真赢家为最低高倍率 $L$，且全部 $K+1$ 种解释对应的相邻得分都至少增加 $l/(2v)$。

即使逐行编码可以看到当前完整时钟，$K$ 种附加回复也必须把其中两个高倍率放在同一组。两种权重均至少 $w_2\,2^{-K-1}$，故方括号 (4) 在该事件对应的观测上至少为
$$
 w_2\,2^{-K-2}\{l/(2v)\}^2.
$$
这项对全部赢家和时钟积分时，$w_2$ 正好把积分变为“真实赢家类别为 2”的联合概率，无需乘候选对个数。故
$$
 \liminf(I_J-I_K)\ge p_0\,2^{-K-3}\{l/(2v)\}^2>0.
$$
取 $h=v,\ l=v(1-v)$，(8) 的两项极限均为 $v(2-v)$。在 $v\uparrow x$ 时，信息差右端有严格正极限。式 (5) 得证 (2)。

若 $K_n$ 不趋于无穷，存在一条子序列的状态数有固定上界，沿它不可能达到 J 的首项。这个结论限定了**每个赢家分别留有同样的有限副码上限**的编码。额外位数为 $b-\log_2 M$，且所有编号采用等宽副码时，须使它趋于无穷。单个有限 $K$ 的定量差距随 $K$ 衰减很快。用此下界给 24 位或 32 位实现排优先级，可能远低于梯度计算误差。

## 5. 同载荷、更多辅助行的强对照

### 5.1 无需公开赢家概率的多行算法

给定两侧都能使用的已知参考抽样律 $p$，例如均匀分布。取 $m$ 行独立公共指数时钟，令 $X_l$ 和 $Y_l$ 分别是行为律 $q$ 与参考律 $p$ 的赢家。编码只需知道公共时钟和每行行为赢家，不读取 $q_{X_l}$。令 $k$ 为不匹配行数。$k=0$ 发一个空码。否则发 $k$、首次不匹配的行号 $j$ 以及该行 $X_j$。接收端计算
$$
 \widehat\mu=\mu_p+\frac{k}{m}(s_{X_j}-s_{Y_j}).
$$
空码时只输出 $\mu_p$。给定全部失配指示，首个失配对与每个失配对具有相同的失配条件分布。故该式与 $m$ 行全部差值的样本均值加 $\mu_p$ 同期望，逐表无偏。若 $\delta=P(X\ne Y)$，则
$$
 E\|\widehat\mu-\mu_q\|^2\le
 4E[(k/m)^2]=4[(1-1/m)\delta^2+\delta/m],
 \qquad \delta\le\frac{2x}{1+x}. \tag{9}
$$
末项由公共指数赢家的匹配概率下界得到。[公共赢家计算 §2.1](joint_disclosure.md)

可行 $(k,j)$ 满足 $k,j\ge1,\ k+j\le m+1$，故只需 $1+M m(m+1)/2$ 个码字。只要发送端同时比较两律，接收端只重放一个公开编号 $Y_j$，最终向量仍只用两个动作分数和已知 $\mu_p$。可用逐行扫描维护首个失配和累积计数，无需存储其他赢家。代价是编码端要做 $m$ 行比较，若两侧的参考律不可共同取得，还会增加同步成本。

### 5.2 一个足以排除全局同字节最优的例子

取 $m=14,\ M=151936$，需要 $1+105M=15,953,281$ 种码字，24 位可承载。若 $x=1/25$，$\delta\le1/13$，(9) 至多 $4/91\approx0.04396$。单行 J 的逐表无偏大支持下界为 $x(2-x)=49/625=0.0784$。这个比较的严格结论针对 $p$ 均匀、$M\to\infty$、每位置可用 $\lceil\log_2(1+105M)\rceil$ 位的序列。在该序列上，相同位数允许多行共同编码时，这个 G 方案的统一风险上界严格低于**单行** J 的渐近最坏无偏下界。$M=151936$ 的实数只验证载荷和 (9) 的上界，不给该有限词表的 J 误差下界。

因此从单行 J 最优常数推断任意同字节通信机制最优会失败。该反例需要 14 次独立竞争和可共用的参考律。仅有固定赢家 ID 和同一次调用时，(1) 排除了对所有 $p,q,s$ 达到 J 最坏首项的 G 后处理。真实 Qwen 的比较应同时记录辅助调用行数、随机数生成和扫描、权重同步、实际载荷与完整参数误差。

## 6. 当每个赢家可以分到不同数目的副码

**定理。** 在 $n\to\infty,\ n\max p_i\to0$ 下，每行必须可解出原赢家 $X$，但双方可以根据公开时钟、此前公开的赢家编号和独立公共随机数，为各个可能的 $X$ 动态分配附加状态。其余输入与 §1 相同。每行总状态数仅
$$
 M+\lceil M n^{-1/16}\rceil=M+o(M) \tag{10}
$$
就存在达到 J 的 $x(2-x)$ 首项、对每张表严格无偏的策略。若每行分配时必须给词表内每个编号保留至少一个状态，固定 $M+O(1)$ 个状态达不到 J 首项。后者直接来自 (2)，因为每个赢家都只能得到有界的副码个数。两个结论之间仍有缺口。

这里的位数按 $\lceil\log_2(\text{状态数})\rceil$ 计。$M$ 为 2 的幂时，$M+o(M)$ 仍可需要整整多一位。若 $M$ 已有足够多的固定宽度空码，则有机会在同一位宽中容纳全部状态。该结论依赖大量**同一固定前缀**的独立辅助行和精确公共时钟。它不保证单次调用、固定 24 位或实际服务吞吐的优势。

### 6.1 码本

取
$$
 m=\lfloor\sqrt n\rfloor,\quad
 \eta=n^{-1/4},\quad K=\lfloor n^{1/8}\rfloor,\quad
 s=\left\lfloor\frac{\lceil M n^{-1/16}\rceil}{K+1}\right\rfloor .
$$
以下只需考虑 $n$ 充分大，故 $M/n\to\infty,\ s\asymp M n^{-3/16}$、$m=o(s)$。前 $m$ 行只发赢家，记出现过的编号集为 $\Xi$。在其后的每行，双方根据公开时钟独立重现
$$
 \mathcal A=\Xi\cup\{i:E_i\le\eta\}.
$$
若 $|\mathcal A|\le s/2$，则选取整个 $\mathcal A$ 并从其余编号中均匀无放回补至 $s$ 个。否则直接在全部 $M$ 个编号上均匀选 $s$ 个。补选随机数与当前及其他行独立，双方共享。记选中集合为 $\mathcal S$。给定 $\Xi,E$，各编号的入选概率 $\pi_i$ 为 1、$(s-|\mathcal A|)/(M-|\mathcal A|)$ 或 $s/M$，因此 $\pi_i\ge s/(2M)$。

若 $X\in\mathcal S$，它有 $K+2$ 种状态，使用[定长时钟消息 §1](clock_packet.md) 中分辨率 $K$、窗宽参数 $R=K+1$ 的逐行量化。否则只给该编号一个状态。双方按编号顺序分配连续整数即可解出赢家和选中时的量化值，所需状态数为 $M+s(K+1)$，满足 (10)。真实发送端只需当前行的 $X,q_X$ 和公开资料。所有行的公共时钟都按原律独立生成，没有事后挑行。

### 6.2 未选中概率和无偏校正

设 $I=\mathbf1_{\{X\in\mathcal S\}}$，$\mathcal B$ 表示 $|\mathcal A|>s/2$ 或 $X\notin\mathcal A$。对任意 $q$，
$$
\begin{aligned}
 P(X\notin\mathcal A)
 &=\sum_i q_i(1-q_i)^m\exp(-\eta/q_i)
 \le\exp(-2\sqrt{m\eta}),\\
 P(|\mathcal A|>s/2)&\le \exp(-c s).
\end{aligned}\tag{11}
$$
第一式使用 $T=E_X/q_X$ 与 $X$ 独立，且 $\Xi$ 独立于当前行。第二式中 $|\Xi|\le m=o(s)$，时钟不超过 $\eta$ 的个数是二项式，均值至多 $M\eta=o(s)$，标准指数矩即得。故 $P(\mathcal B)$ 比 $n$ 的任意负幂更小。这个概率对第一批先导和当前行同时积分。

记同一行若始终得到丰富副码时可计算的向量为 $Z$，只用赢家时可计算的基准为 $Z_0$。给出
$$
 \widetilde Z=Z_0+\frac{I}{\pi_X}(Z-Z_0). \tag{12}
$$
$Z,Z_0$ 不使用选集的补选随机数，$I=0$ 时直接输出 $Z_0$。给定该行 $E,X,q_X$、量化抖动、第一批和前序先导，(12) 对补选随机数的均值恰为 $Z$。增加的无条件方差迹为
$$
 E[(\pi_X^{-1}-1)\|Z-Z_0\|^2]
 \le (2M/s)\sqrt{P(\mathcal B)\, E\|Z-Z_0\|^4}. \tag{13}
$$
这是逆纳入概率校正。仅令未选中时输出 $s_X$ 而在选中时保留原估计，通常无法保证条件无偏。

### 6.3 两批先导与首项

沿用[定长时钟消息 (1)–(4)](clock_packet.md) 的 $W,w,C,\rho,L_s,D(r),\bar D$ 等符号。该文的基本估计记为 $Z_{\rm base}$，系数 $\gamma=1-x$。使用第 $m+1$ 到 $2m$ 行，以 $Z=\mathbf1_W L_s/w,\ Z_0=0$ 作 (12)，将 $m$ 个 $\widetilde Z$ 的均值记为 $B_0$。余下 $n-2m$ 行使用
$$
 Z=Z_{\rm base}+\gamma\mathbf 1_W(C/\rho-1) B_0,\qquad
 Z_0=s_X.
$$
逐行作 (12) 后取均值。给定前两批后最后一批相互独立，每行条件期望为 $\mu_q$。第二批给定第一批时条件均值为 $\bar D$。

下面核对 (13) 中所需的矩。给定 $T,X$ 和抖动比例，窗内 $C\le T$，额外落选项计数 $N_0$ 是独立 Bernoulli 之和，条件均值至多 $T\sum_i (rp_i-q_i)_+\le T$。有 $\|L_s\|\le N_0+T$，因为除指示的 1 外，其余正部之和至多 $C\sum p_i$。$N_0$ 各阶下降阶乘矩至多相应的 $T$ 次幂，将四次方展开并对标准指数 $T$ 积分，得 $E\|\mathbf1_W L_s\|^4\le C_0$ 一致有界。$w,\rho$ 均趋于 1。于是第二批每行的 (13) 为 $o(1)$，
$$
 E\|B_0-\bar D\|^2=O(1/m),\qquad
 E\|B_0\|^4=O((M/s)^4),
$$
后者由 $\pi_X\ge s/(2M)$ 和 Jensen 得。当前行的时钟、赢家和量化抖动与 $B_0$ 独立，故最后一批的 $E\|Z-Z_0\|^4=O(1+(M/s)^4)$ 也只按多项式增长。由 (11)–(13)，每行额外误差为 $o(1)$。完整副码时的界只用先导 $\bar D$ 无偏及均方误差趋零，故仍给出每行 $x(2-x)+o(1)$ 的风险上界。最后一批给定前两批后的均值固定，故其均值风险为 $[x(2-x)+o(1)]/(n-2m)$。J 可以模拟整个动态方案，所以下界相同。

这一构造只在统计调用层面优于均匀分配副码的位数要求。公开时钟的同步、对整行生成激活标记、求前缀编号秩、补选和逆纳入权重都有实际成本。若每个位置仅调用一两次，先导阶段无法按渐近条件工作。

### 6.4 更少状态的充分条件

上一构造易于解释。调整入选概率后还可把 (10) 推到
$$
 M+S_n,\qquad S_n n/M\to\infty. \tag{14}
$$
仍为逐表无偏和任意固定 $0<x<1$。取
$$
 a=\min(S_n n/M,\sqrt n),\quad m=\lfloor n/\sqrt a\rfloor,\quad
 K=\lfloor a^{1/4}\rfloor,\quad s=\min\{M,\lfloor S_n/(K+1)\rfloor\}.
$$
则 $m\to\infty,\ m=o(n)$，$M/(ms)\to0$。第一批 $m$ 个 ID 后记各编号出现数 $N_i$。在每一个后续行中，给定第一批和当前公开时钟，置
$$
 w_i=\left(1+\frac{mE_i}{1+N_i}\right)^{-2},\quad
 W=\sum_i w_i,\qquad \pi_i=\min(1,s w_i/W).
$$
$\sum\pi_i\le s$。用公共的独立均匀数 $U\in[0,1)$，把长度为 $\pi_i$ 的区间首尾相接。若该区间含 $U+k$（某个非负整数 $k$），就设编号 $i$ 入选，区间左闭右开。区间长度至多 1，入选概率恰为 $\pi_i$，选中的编号数至多 $s$。入选的编号分配 $K+2$ 个状态，其余各一个。按 §6.3 执行第二批先导和正式估计，仍用 (12)。

**额外风险。** 由标准指数密度至多 1，给定第一批时
$$
 E[w_i\mid(N_j)]\le (1+N_i)/m,\qquad E[W\mid(N_j)]\le M/m+1 .
$$
$w_i$ 条件独立且不超过 1。对每个固定正整数 $l$，把 $W^l$ 展开后按不同下标个数分组，重复幂用 $w_i^k\le w_i$ 控制，得 $EW^l=O_l((M/m)^l)$。另一方面，给定 $X=i$，有 $E_i=q_i T$，$T$ 为标准指数，独立于第一批，$N_i\sim\operatorname{Bin}(m,q_i)$。令 $u=mq_i$。若 $u\le1$，$u/(1+N_i)\le1$。若 $u>1$，在 $N_i\ge u/2$ 时比值至多 2，反之概率至多 $e^{-u/8}$，比值至多 $u$。故每个固定 $l$ 都有
$$
 E[w_X^{-l}]\le C_l,\qquad
 E[(\pi_X^{-1}-1)^l]\le E[(W/(s w_X))^l]
 \le C'_l(M/(ms))^l .
$$
最后一步使用 Cauchy–Schwarz 取两倍矩。结论对每张表一致。第二批先导的完整副码估计有任意固定阶矩界，这从 §6.3 的下降阶乘矩推导直接得到。逆纳入估计的四阶矩给定其余变量后仅多一个 $\pi_X^{-3}$，再用 Cauchy–Schwarz 可知无条件四阶矩一致有界。故 $E\|B_0\|^4=O(1)$。最后一批每行 $\|Z-Z_0\|$ 的四阶矩也一致有界。式 (13) 的左边按 Cauchy–Schwarz 至多 $O(M/(ms))=o(1)$，代入 §6.3 得 (14)。选择用的 $W$ 是局部权重总和，与 §6.3 的量化窗事件分别计算。

## 7. 证据范围、已有工作及复核入口

### 7.1 已有先例

| 原文位置 | 与本文的关系 |
| --- | --- |
| Barnes、Han 与 Özgür，第 3 页引理 1–2，第 5–6 页顺序通信模型。 | 量化得分为条件期望，Fisher 信息中损失条件方差。顺序信息按条件得分增量求和。这两步已有直接先例。本文用原始完整时钟下同时有正后验权重的获胜倍率证明损失严格为正。[原文](https://arxiv.org/pdf/1902.02890#page=3) |
| Gassiat 与 Stoltz，第 2 页定理 4。 | 使用 van Trees 下界处理可偏估计器。置换模型无连续观测的参数依赖支撑问题，因为 $\theta$ 只改有限类别先验概率。[原文](https://arxiv.org/pdf/2402.06431#page=2) |
| Li 与 El Gamal，第 3 页 Definition 1 与第 4 页的压缩描述。 | 以 Poisson 竞赛和共享随机数产生并压缩随机编号是已有思路。这里固定每行至多可用的状态数，必须保留赢家编号，同时要按未知规律恢复线性泛函。[原文](https://arxiv.org/pdf/1701.02827#page=3) |
| Chai 与 Wang，第 9 页定理 2、第 12 页定理 4。 | 在水印比例问题中已有公开完整随机向量加赢家的上下界。本文需要重复访问同一未知律、识别赢家概率和额外副码在该线性估计目标下的作用。[原文](https://arxiv.org/pdf/2607.00224v2#page=9) |

§6 的抽样校正使用经典逆纳入概率，§5 采用公共噪声差分。待审查的增量在受限逐行接口的可证明缺口和动态副码能否消除它。现有检索范围无法保证首创性。另见[路线一对照](../../../literature_notes/route_one_prior.md)。

### 7.2 合成算术核验

以下 Python 3 标准库程序枚举 90 种块内置换、3 个候选包在五种倍率下的 125 张类别表，核对条件类别得分和三种高倍率解释的次序。所选时钟避开比较平分。还检查 384 个动态码本和真实赢家的组合、入选校正的条件均值与误差、§1 和 §5 的数值例。Poisson 极限、冲突概率和渐近下界依赖正文证明。

~~~python
from fractions import Fraction as F
from itertools import combinations, permutations, product
from math import prod

# Derivative of the block tilt at theta=0.
labels = set(permutations([0, 0, 1, 1, 2, 2]))
sign = (1, 1, 1, -1, -1, -1)
for i, j in product(range(6), range(3)):
    scores = [
        sum(s*(c-1) for s,c in zip(sign,row)) for row in labels if row[i] == j
    ]
    assert F(sum(scores),len(scores)) == F(6,5)*sign[i]*(j-1)
print("permutations",len(labels))

# Posterior at a fixed clock row, with three possible high multipliers.
z = [F(1,8), F(1), F(64), F(128), F(256)]
v = F(1,4)
p = [v/(1-z[0]), F(0)] + [v/3/(value-1) for value in z[2:]]
p[1] = 1-sum(p)
d = [-v*(1-v), F(0)] + p[2:]
d[1] = -sum(d)
assert sum(p)==sum(a*b for a,b in zip(p,z))==1
clocks = (F(64), F(3,4), F(2,5))
mass, derivative = [F(0) for _ in z], [F(0) for _ in z]
for row in product(range(5),repeat=3):
    times = [e/z[i] for e,i in zip(clocks,row)]
    assert len(set(times)) == 3
    if min(times)==times[0]:
        likelihood = prod(p[i] for i in row)
        mass[row[0]] += likelihood
        derivative[row[0]] += likelihood * sum(d[i]/p[i] for i in row)
scores=[]
for j in range(2,5):
    weight, score = p[j], d[j]/p[j]
    for e in clocks[1:]:
        allowed = [k for k in range(5) if z[k] <= e*z[j]/clocks[0]]
        total = sum(p[k] for k in allowed)
        weight *= total
        score += sum(d[k] for k in allowed)/total
    assert mass[j] == weight and derivative[j] == weight*score
    scores.append(score)
assert mass[0] == mass[1] == 0 and scores[0] < scores[1] < scores[2]
assert mass[2] + mass[3] + mass[4] > 0
print("high explanations",len(scores))

# Dynamic inclusion and exact decoding, M=6,s=3,K=2.
universe = set(range(6))
cases=0
for size in range(7):
    for active in combinations(universe,size):
        required = set(active) if 2*size<=3 else set()
        subsets = [required | set(extra) for extra in
                   combinations(universe-required,3-len(required))]
        for selected in subsets:
            mapping={}
            for i in sorted(universe):
                for symbol in range(4 if i in selected else 1):
                    mapping[len(mapping)] = (i,symbol)
            assert len(set(mapping.values())) == len(mapping) == 15
        for winner in universe:
            pi = F(1) if winner in required else F(3-len(required),6-len(required))
            values = [winner+int(winner in group)/pi*(2-winner) for group in subsets]
            assert sum(values)/len(values) == 2
            assert sum((v-2)**2 for v in values)/len(values) == (1/pi-1)*(2-winner)**2
            cases += 1
print("selection cases",cases)

x = F(1,4)
assert x+x*(1-x)/(1-F(3,16)*x*(1-x)) == F(439,988) > F(7,16)
m, delta = 14, F(1,13)
assert 1 + m*(m+1)//2*151936 == 15953281 < 2**24
assert 4*((1-F(1,m))*delta**2+delta/m)==F(4,91)<F(49,625)
~~~

预期输出如下。

~~~text
permutations 90
high explanations 3
selection cases 384
~~~

## 8. 当 TV 半径很小时，G 的首项也能精确确定

下文建议优先使用这个极限比较。$R_{G,0}$ 限制已知表 $s$ 在 $p$ 下均值为零且每项范数至多 1。允许任意偏差或逐表无偏。先固定 $x>0$ 作大支持极限，再让 $x$ 减小。对任意 $n\to\infty,\ n\max p_i\to0$ 的序列，
$$
 \boxed{\lim_{x\downarrow0}\liminf_{n\to\infty}\frac{nR_{G,0}}x
 =\lim_{x\downarrow0}\limsup_{n\to\infty}\frac{nR_{G,0}}x=4.}\tag{15}
$$
J 在这两步极限中的值为 2。逐表无偏且固定 $n\ge1$，先让 $\max p_i\to0$ 的 G 和 J 也分别为 4 和 2。对任意有界、均值不限的表，以下给出 G 的相同下界，配对上界则保留均值条件。

### 8.1 直接配对已达到 G 的小半径常数

令 $X,Y$ 为同一行时钟在 $q,p$ 下的赢家，$w_i=p_i/q_i$，$K_{ij}=P(X=i,Y=j)$。对 $i\ne j$，若 $w_i\ge w_j$ 则 $K_{ij}=0$。否则
$$
 K_{ij}=q_i p_j\int_{w_i}^{w_j}
 \frac{dt}{(\sum_l q_l\max(t,w_l))^2}
 \le q_i p_j-p_i q_j.
$$
等式见 [trial_design.md §2.1](trial_design.md)。不等式用 $\sum_lq_l w_l=1$。于是
$$
 K_{ij}\le(q_i-p_i)_+p_j+p_i(p_j-q_j)_+ .
$$
若 $\mu_p=0$，则 $\sum_j p_j\|s_i-s_j\|^2=\|s_i\|^2+\sum_jp_j\|s_j\|^2\le2$。对两项分别求和得 $E\|s_X-s_Y\|^2\le4x$。取 $n$ 行的配对差均值，逐表无偏，风险至多 $4x/n$。若 $\mu_p$ 非零，沿用 §5 的均值校正可以保证无偏。J 的单行上界取 [race_constant.md 式 (4)](race_constant.md) 的 $2x/(1+x^2)$，与 §3.2 的下界 $x(2-x)$ 在小半径首项匹配。

### 8.2 镜像的稀有倍率

固定 $r>1$，用 §2 的极限单行实验，三类倍率、权重和切向量取
$$
 z=(1/r,1,r),\quad
 \pi=(rv/(r-1),\ 1-(r+1)v/(r-1),\ v/(r-1)),\quad
 d=(-r/(r-1),\,1,\,1/(r-1)).
$$
$v>0$ 足够小，先令主问题 $n\to\infty$，之后令 $v\uparrow x$。有 $\sum d_i=0,\ A=\sum z_i d_i=2$。低倍率和高倍率称作稀有类，其归一化得分分别为 $-1/v,1/v$，普通类得分为 $1/\pi_1$，均另乘该点的符号。G 的得分只用公开时钟和赢家，把未知类别全部积分掉。

给定时钟，记最早点为 0，其位置为 $y$。只需看不晚于 $r^2y$ 的候选，记总数为 $M_0$，在 $(y,ry)$ 内的其他点数为 $N$，按升序记作 $1,\ldots,N$。给定 $y$ 后 $N\sim\mathrm{Pois}((r-1)y)$。至多出现一个稀有类别时，赢家改变仅有下列两种来源。

1. 点 0 取低倍率且 $N\ge1$，赢家是点 1。
2. 任一 $j\in\{1,\ldots,N\}$ 取高倍率，赢家是 $j$。

在固定候选集和符号下，两个或更多稀有类别的概率为 $O_{M_0,r}(v^2)$，它们对导数的贡献为 $O_{M_0,r}(v)$。记赢家 $j$ 的边缘概率为 $P_j$、在归一化局部方向上的导数为 $\dot P_j$。若 $N\ge1$，
$$
 P_1/v\to (1+r)/(r-1),\quad
 \dot P_1\to(\sigma_1-r\sigma_0)/(r-1).
$$
若 $2\le j\le N$，$P_j/v\to1/(r-1)$，$\dot P_j\to\sigma_j/(r-1)$。点 0 概率趋于 1 且导数有界，乘 $v$ 后的信息贡献趋零。其他点获胜需要至少两个稀有类别，$v\dot P_j^2/P_j\to0$，由完整类别得分平方在该事件上的期望至多 $O_{M_0,r}(1)$ 可见。整个条件信息乘 $v$ 至多是所有候选类别完整信息乘 $v$，即 $vM_0\sum d_i^2/\pi_i=O_r(M_0)$，故可以使用支配收敛。

由符号独立公平，$EN=r-1$、$P(N\ge1)=(r-1)/r$，得
$$
 \lim_{v\downarrow0}v I_1
 =\frac{1+r^2}{(r-1)(1+r)}P(N\ge1)
    +\frac{E(N-1)_+}{r-1}
 =\frac{2r}{1+r}.
$$
式 (5) 的下界给出先大支持、后 $x\downarrow0$ 的下极限至少 $2(1+r)/r$。最后 $r\downarrow1$ 得 4。若需有理权重，可先取有理 $r,v$，对每个 $x$ 取 $v<x$ 且 $v/x\to1$。将 $r$ 与 $v$ 同时送到边界需要另外分析。

## 9. 固定半径的数值下界与副码比较

### 9.1 只用三类得到可计算的更紧下界

另取三类倍率 $(\zeta,1,r)$，$r>1$。按 §3.2 给低类负差 $v$，全部正差 $v$ 由高类承担。对固定 $0<v<x$，令 $\zeta\downarrow0$ 后写
$$
 a=v,\quad c=v/(r-1),\quad b=1-a-c>0,\quad f=1-c.
$$
取 $0<l<1$、$d_0=-l,\ d_2=(1-l)/(r-1),\ d_1=-d_0-d_2$。目标斜率极限为 1，J 的信息极限为
$$
 I=\frac{d_1^2}b+\frac{r d_2^2}c+\frac{d_0^2}a+(r-1)\frac{d_2^2}f.
$$
在 (4) 只保留普通和高倍率解释的两点损失。条件于真实赢家为普通类及最小时刻 $T$，在 $(T/r,T)$、$(T,rT)$ 两个区间的其他点数分别记为 $i,j$。取 $\zeta<1/r$，更早点在两种解释下只可能是低类，超过 $rT$ 的点均不约束。两个区间的点数独立，极限均值分别为 $uT,wT$，其中 $u=a(1-1/r)$、$w=f(r-1)$。对 $T$ 积分，并包括普通类获胜的概率，得到
$$
 m_{ij}=b\binom{i+j}i\frac{u^i w^j}{(1+u+w)^{1+i+j}} .
$$
高倍率解释对普通解释的后验赔率与两者得分差平方的条件期望为
$$
 o_{ij}=\frac cb\left(\frac fa\right)^i f^{-j},\qquad
 V_{ij}=(d_1/b-d_2/c)^2+i(d_0/a+d_2/f)^2+j(d_2/f)^2.
$$
第一式由 (6) 的区间比例给出，第二式使用各点符号独立公平。因此对任意正整数 $L$，
$$
 \liminf nR_G\ge
 \left[I-\sum_{i+j<L}m_{ij}\frac{o_{ij}}{1+o_{ij}}V_{ij}\right]^{-1}. \tag{16}
$$
每项都非负，只算有限项仍给严格有效的下界。先固定 $L$ 再取 $v\uparrow x$，全部公式连续。仍适用于逐表无偏且固定 $n$ 的版本。例取 $L=32$。

| $x$ | $r$ | $l$ | G 的 $nR$ 下界，向下取整 | 单行 J 无偏风险上界 |
| --- | --- | --- | ---: | ---: |
| $1/25$ | $9/4$ | $49/100$ | 0.10120 | 0.07988 |
| $1/10$ | 3 | $19/40$ | 0.23444 | 0.19802 |
| $23/125$ | 4 | $9/20$ | 0.38978 | 0.35595 |
| $1/5$ | 4 | $9/20$ | 0.41576 | 0.38462 |
| $1/4$ | 5 | $7/16$ | 0.49049 | 0.47059 |

这里单行 J 上界向上取整。表中 $x$ 是预先给的 TV 球半径。旧数据的平均 TV 不能代替这一条件。G 下界针对一族已知表和未知行为律的最坏风险，同一具体真实模型未必有此差距。

### 9.2 固定副码的单行收益区间

在同一组半径上，把固定 $K$ 和窗宽参数 4096 代入[码字上界](clock_packet.md)，采用只由半径决定的系数。依该文的 $w,\rho,\rho_2,\sigma_r^2,A,B$，令
$$
 Q_x=\rho+(1-AB)\rho_2 x^2+\sigma_r^2,\quad
 \gamma=\rho(1-x)/Q_x,\quad
 U_x=1-w\rho^2(1-x)^2/Q_x.
$$
因 $0<\gamma\le1$，对 $t\le x$ 的每张表，连同窗外回退的风险至多 $U_x$。系数还可以按以下程序略作向内取整。每列上界向上取至 $10^{-5}$，G 下界向下取至同一精度。

| $x$ | G 无偏单行最坏风险的大支持下界 | $K=108$ 上界 | $K=28266$ 上界 |
| --- | ---: | ---: | ---: |
| $1/25$ | 0.10120 | 0.11677 | 0.08208 |
| $1/10$ | 0.23444 | 0.22984 | 0.19983 |
| $23/125$ | 0.38978 | 0.38074 | 0.35715 |
| $1/5$ | 0.41576 | 0.40812 | 0.38571 |
| $1/4$ | 0.49049 | 0.49025 | 0.47134 |

在后四个半径下，这两档的单行无偏上界都严格低于 G 的无偏最坏风险下界。第一档半径中 $K=108$ 的上下比较没有结论。这是固定 $K$、$\max p_i\to0$ 且 $n=1$、所有估计器逐表无偏的极小极大比较。$M=151936$ 时两种 $K$ 对应 24、32 位配置。让 $M$ 增长的证明中实际总位数也随之增长。此处没有给出 $M=151936$ 自身的非渐近 G 下界，更无法由表中数字推出实际模型的训练收益。

### 9.3 有理数程序

以下程序在 Python 3 中以有理数核验 (16) 的 528 个计数项以及单行定长码字上界。$\log 2$ 用 $2\operatorname{atanh}(1/3)$ 级数，按公比 $1/9$ 控制尾部。指数负幂用交错级数夹逼。$B-A=12\log 2$，所以 $w=e^{-A}\cdot4095/4096$，不需在大自变量处用短级数。所有断言均用精确分数，浮点数只作打印。

~~~python
from fractions import Fraction as F
from math import comb
def certificate(v, r, l, terms):
    a,b,c = v,1-v-v/(r-1),v/(r-1)
    f = 1-c
    u, w = a*(1-1/r), f*(r-1)
    d0,d2 = -l,(1-l)/(r-1)
    d1 = -d0-d2
    info = d1*d1/b + r*d2*d2/c + d0*d0/a + (r-1)*d2*d2/f
    for k in range(terms):
        for i in range(k+1):
            j = k-i
            mass = b*comb(k,i)*u**i*w**j/(1+u+w)**(k+1)
            odds = c/b*(f/a)**i/f**j
            loss = ((d1/b-d2/c)**2 + i*(d0/a+d2/f)**2 + j*(d2/f)**2)
            info -= mass * odds/(1+odds) * loss
    return 1/info
cases = [
    (F(1,25),F(9,4),F(49,100),10120),
    (F(1,10),F(3),F(19,40),23444),
    (F(23,125),F(4),F(9,20),38978),
    (F(1,5),F(4),F(9,20),41576),
    (F(1,4),F(5),F(7,16),49049),
]
for x,r,l,lower in cases:
    bound = certificate(x,r,l,32)
    assert bound*100000 >= lower
    print(x, lower, float(bound))

# Rigorous rational enclosure for packet risk. Use A=12 log(2)/4095.
def inverse_exp_bounds(a,b):
    # Exp(-x) for x in [a,b], b<1
    from math import factorial
    assert 0 <= a <= b < 1
    def partial(x,n):
        return sum((-x)**j / factorial(j) for j in range(n+1))
    return partial(b,9), partial(a,10)

# log(2) = 2 atanh(1/3)
log_lo = sum(F(2,(2*i+1)*3**(2*i+1)) for i in range(13))
log_hi = log_lo + F(9,4*27*3**27)
A0,A1 = 12*log_lo/4095,12*log_hi/4095
win_lo = F(4095,4096)*inverse_exp_bounds(A0,A1)[0]
time_var_hi = 1-4096*A0*A0
for k in (108,28266):
    h0,h1 = 12*log_lo/k,12*log_hi/k
    rho_lo = (1-inverse_exp_bounds(h0,h1)[1])/h1
    rho_hi = (1-inverse_exp_bounds(h0,h1)[0])/h0
    nu_hi = (1-inverse_exp_bounds(2*h0,2*h1)[0])/(2*h0)
    printed=[]
    for x,r,l,lower in cases:
        quad = rho_hi + time_var_hi*nu_hi*x*x + nu_hi-rho_lo*rho_lo
        gamma = rho_lo*(1-x)/quad
        assert 0<gamma<1
        upper = 1-win_lo*rho_lo*(1-x)*gamma
        rounded = -((-100000*upper)//1)
        if k == 28266 or x != F(1,25):
            assert rounded < lower
        printed.append(rounded)
    print(k, printed)
~~~
