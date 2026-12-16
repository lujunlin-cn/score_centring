# 辅助赢家、公共噪声与赢家概率的三种风险曲线

2026-12-16 · 路线一 · 供独立证明复审的数学稿

**结论。** 固定同一主日志和同一待恢复的全参数中心项，给辅助赢家附上生成噪声或其精确概率，会带来不同的统计代价。联合资料允许直接观察给定赢家时刻后具有独立单侧噪声的未见动作概率。随预算从稀疏到接近词表覆盖，两种资料的联合收益可以从常数倍以内变为严格的阶数改进。以下结果针对调用行数、最坏有界分数表和连续精确接口。单个 Qwen 快照上的增益、通信和训练成本须用另外的资料判断。

## 1. 对象与结论

给定已生成的主回答、奖励和所有更新系数。已知部分可精算。某前缀未知集合包括 $M$ 个动作，采样器未知条件律为 $q$，已知代理为 $p$，两者均为严格正概率表。设已知 $\mathrm{TV}(q,p)\le\varepsilon$，$0<\varepsilon\le1$。已知分数表 $s_i$ 可为任意维欧氏向量，$\|s_i\|\le1$。目标为 $\mu(q)=\sum_iq_i s_i$。若行为剩余质量为 $\tau$、合并的主日志系数为 $A$，本节点占整组恢复误差的权重为 $A^2\tau^2$。不同节点的估计误差若条件独立且条件均值为零，风险可直接相加。更一般地只需加权交叉项之和为零。[固定组的精确目标及合并条件](query_math_review.md)

每次独立生成一整行 $E=(E_1,\ldots,E_M)$，各项独立服从速率 1 的指数分布，令 $Y=\arg\min_i E_i/q_i$。赢家的分布是 $q$。真实参数在 $n\ge1$ 行随机性生成前固定。每行都与主回答及其他行独立。没有额外点名查询、排序、完整重放、可选噪声或新奖励。

| 记号 | 每次给出的资料 |
|---|---|
| $P$ | 赢家 $Y$ 与精确 $q_Y$，即 probability-revealing sample |
| $G$ | 赢家 $Y$ 与整行 $E$。实际种子能重放这整行时才具有相应信息 |
| $J$ | 联合观测 $(Y,E,q_Y)$ |

$R$ 为给定 $p,M,n,\varepsilon$ 后，允许所有可测、可随机化策略对所有合法 $q,s$ 的最坏平方欧氏误差的下确界。策略读取整张已知表 $s$。$R^{\rm ub}$ 要求对每个 $q,s$ 给定主日志后均无偏。下方 $\asymp$ 隐藏绝对正数常数，另有标注者除外。下界可用 $p$ 均值为零的标量分数实现，即 $\theta=0$ 时仿射 logits $\log p_i+\theta s_i$ 的普通分数。

将 $p_{(1)}\le\dots\le p_{(M)}$ 升序排列，记
$$
D=D_p(\varepsilon)=\max\{d:\sum_{i=1}^d p_{(i)}\le\varepsilon,\ 0\le d\le M\}.
$$

**定理 1，任意正代理。** $M\ge2$ 时
$$
 R_G^{\rm ub}\asymp g=\min\{\varepsilon/n,M/n^2\},
 \qquad R_G\asymp\min\{\varepsilon^2,g\}.
$$
$M\ge3$ 且 $D\ge2$ 时
$$
 R_J^{\rm ub}\asymp j=\min\{\varepsilon/n,D/n^2\},
 \qquad R_J\asymp\min\{\varepsilon^2,j\}.
$$
$M\ge3$ 且 $D<2$ 时，固定 $M,p,\varepsilon$，令 $\beta=1-p_{(1)}-p_{(2)}+\varepsilon\in(0,1)$，则 $n\to\infty$ 时
$$
 R_J\asymp_{M,p,\varepsilon} R_J^{\rm ub}
 \asymp_{M,p,\varepsilon} \beta^n/n^2.
$$
$M=2$ 时 $P,J$ 一次回复均精确。$\varepsilon=0$ 或 $M=1$ 时三者风险为零。

**定理 2，已知均匀代理下的三种曲线。** 设 $p$ 均匀，$M\ge4$ 为偶数，$D=\lfloor M\varepsilon\rfloor\ge2$。令
$$
 a=\begin{cases}
 1/n, & n\le M,\\
 e^{-n/M}/M+D/n^2, & n>M.
 \end{cases}
$$
则 $R_P^{\rm ub}\asymp a$，$R_P\asymp\min\{\varepsilon^2,a\}$，$G,J$ 如定理 1。下表按无偏风险写，允许偏差时每格再与 $\varepsilon^2$ 取小。

| 辅助行数 | $P$ | $G$ | $J$ |
|---|---|---|---|
| $n\le M$ | $1/n$ | $\varepsilon/n$ | $\varepsilon/n$ |
| $n>M$ | $e^{-n/M}/M+D/n^2$ | $\min(\varepsilon/n,M/n^2)$ | $D/n^2$ |

特别取 $\varepsilon=M^{-1/4}$、$n=\lfloor M\log M/16\rfloor$、偶数 $M\to\infty$，即使允许偏差，三者依次为
$$
 \Theta(M^{-17/16}),\qquad
 \Theta(M^{-5/4}/\log M),\qquad
 \Theta(M^{-5/4}/\log^2 M).
$$
因此联合观测可以同时严格优于两种单独观测。另取 $n\gg M/\varepsilon$ 和同一 $\varepsilon$，此时 $P$ 与 $J$ 同阶，$G$ 的最坏风险高出 $1/\varepsilon$ 的量级。反之，在 $n\ll D/\varepsilon$ 时 $G$ 和 $J$ 的最坏风险同阶。真实系统若只给每处数十行，宜先检验公共噪声相对独立编号的效果。大预算例子本身不能预测真实训练效果。

## 2. 两条通用引理

### 2.1 公共噪声下的代理积分

任取可在独立先导数据上确定的严格正代理 $r$。对一行有 $X=\arg\min_i E_i/r_i$，则

$$
 Z_r=\mu(r)+s_Y-s_X,\quad E[Z_r\mid r]=\mu(q),\quad
 E[\|Z_r-\mu(q)\|^2\mid r]\le 8\,\mathrm{TV}(q,r).
$$

事实上，同一编号 $i$ 同时赢的概率由对 $E_i$ 积分得 $1/\sum_j\max(q_j/q_i,r_j/r_i)$，至少为 $\min(q_i,r_i)/(1+\mathrm{TV})$。因此失配概率至多 $2\mathrm{TV}/(1+\mathrm{TV})$，且失配时平方误差项 $\|s_Y-s_X\|^2\le4$。取 $r=p$ 给 $O(\varepsilon/n)$。直接输出 $\mu(p)$ 的可偏风险至多 $4\varepsilon^2$。二元公共随机数估计、共享 Gumbel 控制漂移和先导代理积分各有先例。[原始公式与适用边界](../../../literature_notes/route_one_prior.md)

### 2.2 用与隐藏符号独立的揭示集合做下界

假设一个更强的试验，先给与符号无关的全部随机性，再揭示 $k$ 个符号中的一个随机子集，揭示概率各至多 $\pi\le1/2$。该子集只由上述公开随机性确定。假设目标是已知常量加 $c\sum_{j=1}^k\sigma_j$，可用加强试验模拟实际回复。则

$$
 R^{\rm ub}\gtrsim k c^2/\pi,\qquad R\gtrsim k^2c^2/(1+k\pi).
$$

对逐表无偏下界，取独立公平符号。记 $I_j$ 为揭示指示、$\pi_j=E I_j$。变量 $I_j\sigma_j$ 两两正交，且任何逐表无偏估计 $T$ 满足 $E[(T-ET)I_j\sigma_j]=E[T\sigma_j]=c$，因为未揭示时符号仍独立公平。若 $\pi_j=0$ 且 $c\ne0$，无偏不可能。其余情形由 Bessel 不等式再扣去目标本身方差 $kc^2$，得到至少 $\sum_j c^2(1/\pi_j-1)$。

允许偏差时取 $\Theta\sim\mathrm{Unif}[0,1]$，条件于它使符号独立，取正概率为 $\Theta$。给定揭示集合，记已见符号个数为 $K=\sum_j I_j$、正号数为 $l$，后验为 $\mathrm{Beta}(l+1,K-l+1)$。因 $l$ 的预测分布均匀，平均后验方差为 $1/[6(K+2)]$。未揭示部分目标的条件均值对 $\Theta$ 的斜率是 $2c(k-K)$。由全方差和 Cauchy–Schwarz，
$$
 R\ge \frac{2c^2}{3}E\frac{(k-K)^2}{K+2}
 \ge\frac{2c^2}{3}\frac{(k-EK)^2}{EK+2}.
$$
代入 $EK\le k\pi$ 即得。该引理使用先生成参数、再生成独立公开噪声的试验顺序。正交投影的固定设计先例见[查重笔记 §4.1](../../../literature_notes/route_one_prior.md)。

## 3. 只给赢家和公共噪声

**上界。** 对 $m$ 条独立先导记录，拟合 $\sum_i w_i=0$ 下最小 $\|w\|^2$ 的差分约束
$$
 w_{Y_t}-w_j\ge \log E_{t,Y_t}-\log E_{tj},\qquad j\ne Y_t.
$$
真实 $w=\log q$ 减去算术均值几乎必然严格可行。目标严格凸且强制增长，唯一最优解存在。令 $\hat q=\mathrm{softmax}(\hat w)$。在 $m+1$ 条记录上，由优化的一阶最优性与锥版 Carathéodory，在维数 $M-1$ 的子空间内至多 $M-1$ 个活跃约束的法向量已足以确定唯一解。具体地，最优解的负向量在法锥中，非负组合若含多于 $M-1$ 个向量，可利用线性依赖缩减至少一个系数至零。保留这些约束即保留一阶最优性，严格凸性给出同一解。去掉其他行中的任何一行，解仍满足该行，且留出行和其他行独立，连续噪声保证几乎必然没有留一预测平分。因此在 $m+1$ 行上留一分类错误总数至多 $M-1$，交换性给出新行误判概率至多 $(M-1)/(m+1)$。取 $m=\lfloor n/2\rfloor$，后半独立新行用 §2.1 的 $Z_{\hat q}$ 并直接用失配概率界，得到 $O(M/n^2)$。按已知半径与 $Z_p$ 比较上界即可。$n=1$ 时只用 $Z_p$。

**下界。** $M\ge8$ 时从 $p_i\le2/M$ 的动作取 $2k$ 个，$k=\lfloor M/4\rfloor$，组成 $k$ 对。$2\le M<8$ 时任选一对并令 $k=1$。取

$$
\delta=\min\{\varepsilon/3,M/(1024n),1/8\},\qquad
r=(1-2\delta)p+2\delta\,\mathrm{Unif}([M]).
$$

配对动作 $q_{j,\pm}=r_{j,\pm}\pm\delta\sigma_j/M$，其他动作取 $r_i$。每张表严格为正，总和为 1，TV 至多 $2\delta+k\delta/M\le\varepsilon$。分数先取 $f_{j,\pm}=\pm1$，其他为零，再用 $s=(f-E_p f)/2$。目标随机部分是 $(\delta/M)\sum_j\sigma_j$。

令 $a_i,b_i$ 是各 $q_i$ 的最小、最大值，$A=\sum_i a_i,\ B=\sum_i b_i$。若 $E_i/b_i>\min_{l\ne i}E_l/a_l$ 则 $i$ 必输，若 $E_i/a_i<\min_{l\ne i}E_l/b_l$ 则 $i$ 必赢。若有必胜动作，给出赢家，否则揭示所有未能确定输赢的配对动作的符号，就足以重建真实赢家。揭示集合仅依赖于公开噪声。对一个配对动作，未能确定输赢的概率为
$$
\frac{b_i}{A+b_i-a_i}-\frac{a_i}{B-b_i+a_i}.
$$
因 $A\ge1-\delta,\ B\le1+\delta,\ b_i-a_i=2\delta/M,\ a_i\le7/M$，此概率至多 $(b_i-a_i)/(1-\delta)+2\delta a_i/(1-\delta)^2\le22\delta/M$。每对在 $n$ 行中的揭示概率至多 $44n\delta/M<1/2$。代入 §2.2，$k\ge M/8$、$c=\delta/M$，得无偏下界 $\gtrsim\delta/n$ 和可偏下界 $\gtrsim\delta^2/(1+n\delta)$，即所述量级。若还给 $q_Y$，必胜坐标本身也可能泄露符号，因此这条模拟只用于 $G$。

## 4. 联合观测的可解结构

### 4.1 一个等价统计试验

令 $S$ 为 $n$ 行中至少赢过一次的编号集，$F$ 为未见集。第 $t$ 行的赢家时刻 $T_t=E_{t,Y_t}/q_{Y_t}$ 可由联合回复计算，且 $T_t$ 服从速率 1 的指数分布，与该行的赢家独立。设 $T=\sum_t T_t$。给定所有赢家、已知赢家概率和各行赢的时刻，定义
$$
 U_i=\min_t E_{ti}/T_t,\qquad i\in F.
$$
则
$$
 U_i=q_i+Z_i/T,\qquad Z_i\overset{\rm iid}{\sim}\mathrm{Exp}(1).
$$

**证明。** 条件于第 $t$ 行赢家和时刻，其余坐标的指数变量满足 $E_{ti}\ge q_i T_t$。由无记忆性，$E_{ti}-q_i T_t$ 在所有这些位置上仍为独立的标准指数。对未见 $i$，比值噪声 $E_{ti}/T_t-q_i$ 的各行速率为 $T_t$，所以最小值服从速率 $T$ 的指数分布。不同未见动作条件独立。反过来，若只给赢家、赢家概率、$T$ 和 $U_F$，可按如下方式重建其余资料。在给定 $T$ 后，行时刻比例服从 $\mathrm{Dirichlet}(1,\ldots,1)$ 且与 $U_F$ 条件独立。对每个未见动作独立地按 $T_t/T$ 抽最小比值所处行 $t$，在该行置 $E_{ti}=T_t U_i$，其余行置 $E_{li}=T_l U_i$ 加独立标准指数。已见动作在它赢的行置 $E_{li}=T_l q_i$，其他行再加独立标准指数。全部操作仅用简化资料。两方向模拟均准确，故试验等价。条件指数截断本身可参照已有后验 Gumbel 模拟，本文进一步把未知表的未见项归约为独立单侧观测。[Zhang 等，ICLR 2026，第 5 页](https://arxiv.org/pdf/2603.22216v1#page=5)

**固定表直接估计。** 若 $F\ne\varnothing$，令 $c_F=|F|^{-1}\sum_{i\in F}s_i$、$b_F=1-\sum_{i\in S}q_i$，取
$$
 \widehat\mu_{\rm clock}=
 \sum_{i\in S}q_i s_i+b_F c_F+\sum_{i\in F}U_i(s_i-c_F).
$$
若 $F$ 为空，直接精算。未见集上 $\sum_{i\in F}(s_i-c_F)=0$，故给定赢家与 $T$ 时无偏，条件风险恰为 $T^{-2}\sum_{i\in F}\|s_i-c_F\|^2$。$T\sim\mathrm{Gamma}(n,1)$ 与赢家独立。对 $n\ge3$，风险是
$$
 \frac{E\left[\sum_{i\in F}\|s_i-c_F\|^2\right]}{(n-1)(n-2)}.
 \tag{1}
$$
这里空和为零。$n=1,2$ 的 $T^{-2}$ 期望发散，不能用该式提供统一保证。该直接估计也不借用 TV 邻域，$D\ll M$ 时下节方法才给所需保证。

### 4.2 适应已知代理的上界

$n\ge4$ 时用前 $m=\lfloor n/2\rfloor$ 份样本，$S,F,U$ 只基于这 $m$ 行。已见项置 $v_i=q_i$，未见项置 $v_i=\min(p_i,U_i)$。若 $q_i\le p_i$，则 $v_i\ge q_i$。由 §4.1 及 $T$ 的独立性，$E|v_i-q_i|\le (1-q_i)^m/(m-1)$。若 $q_i>p_i$，未见时误差为 $q_i-p_i$，期望误差至多 $q_i(1-q_i)^m\le1/(m+1)$。两种情形都有更简单的上界 $|p_i-q_i|(1-q_i)^m$。

对 $p$ 最小的 $D$ 项使用 $1/(m-1)$ 界。再对所有 $q_i<p_i/2$ 的项使用同一界。后一集合的 $p$ 质量至多 $2\varepsilon$，故至多有 $2D+1$ 项，否则取其中 $2(D+1)$ 项分两组，每组质量都大于 $\varepsilon$。若 $D<M$，其余动作满足 $q_i\ge p_i/2>\varepsilon/[2(D+1)]$，预期总误差至多
$$
 2\varepsilon \exp\{-m\varepsilon/[2(D+1)]\}\le4(D+1)/m.
$$
从而 $E\|v-q\|_1\lesssim D/m$，直接求和还给出 $E\|v-q\|_1\le2\varepsilon$。归一化 $\hat q=v/\sum_i v_i$ 后 $\mathrm{TV}(\hat q,q)\le\|v-q\|_1$。后半独立样本用 §2.1 的 $Z_{\hat q}$，条件风险至多 $8\mathrm{TV}(\hat q,q)/(n-m)$ 且条件无偏。$n\le3$ 时直接用 $Z_p$，损失至多常数倍。此算法无需知道 $\varepsilon$ 或 $D$，但需能重放整行公共噪声并精算 $\mu(\hat q)$。

### 4.3 $D\ge2$ 的下界

取 $k=\min\{\lfloor D/2\rfloor,\lfloor(M-1)/2\rfloor\}$，于是 $k\ge D/4$。令 $S_0$ 为 $p$ 最小 $2k$ 项，$p(S_0)\le\varepsilon$，并保留至少一个外部动作。设置
$$
\eta=\min\{\varepsilon/(16k),1/(256n)\},\qquad
q_{j,\pm}=(2\pm\sigma_j)\eta,\qquad
q_i=\frac{1-4k\eta}{1-p(S_0)}p_i\quad(i\notin S_0).
$$
各项严格为正。外部的质量差符号相同，故 $\mathrm{TV}(p,q)\le\max\{p(S_0),4k\eta\}\le\varepsilon$。按 §3 构造分数，目标随机部分为 $\eta\sum_{j=1}^k\sigma_j$。令 $T_{\rm out}$ 为外部动作中 $E_i/q_i$ 的最小值，服从速率 $1-4k\eta\ge3/4$ 的指数分布，与配对时钟独立。若一对中存在 $E_i\le3\eta T_{\rm out}$，就额外揭示该对符号。其余对不可能赢。用这些信息能模拟完整噪声、真实赢家及赢家概率。每对的揭示概率每行至多 $6\eta E T_{\rm out}\le 8\eta$，$n$ 行至多 $8n\eta\le1/32$，揭示集合独立于所有符号。

用 §2.2 得无偏下界为常数乘 $k\eta/n$，可偏下界为常数乘 $k^2\eta^2/(1+kn\eta)$。将 $k\asymp D$ 与 $\eta$ 代入，利用 $D\ge2$ 即得两条匹配下界。下界对额外满足逐动作概率上限的截断尾律是否仍适用，须先核实构造可行。

### 4.4 $D<2$ 时只剩一个动作可以很稀有

固定 $M\ge3,p,\varepsilon$。任意动作对的 $q$ 质量总和至少 $L=p_{(1)}+p_{(2)}-\varepsilon=1-\beta>0$。未见集至少两项的概率至多 $\binom M2\beta^n$，否则式 (1) 条件风险为零。故式 (1) 给 $O_M(\beta^n/n^2)$。

下界取最小两项 $i,j$，按原比例把质量之和降至 $L$，其余动作按原比例把总和升至 $\beta$。在两世界交换对内的附加扰动 $(c/n,-c/n)$ 和 $(-c/n,c/n)$。此处 $c>0$ 足够小，使 $i,j$ 质量各自仍为正且都不超过原始 $p_i,p_j$，两世界均在所给 TV 邻域。取这对的相反分数再按 §3 居中，目标相差 $2c/n$。耦合两世界使用相同的全部时钟。若每行中，外部赢家的时刻均小于这对在两边最快可能的时刻，则每行赢家与其概率、公共噪声完全相同。指数竞赛给出该事件概率
$$
 \left(\frac{\beta}{\beta+L+2c/n}\right)^n\ge e^{-2c}\beta^n.
$$
在该事件上两世界的平均平方误差至少 $c^2/n^2$。这给允许偏差的匹配下界。这里 $c$ 依赖于给定的 $p,\varepsilon$。若仅给 $P$，将扰动改为固定的 $(c,-c)$，两世界在全未抽到该对的事件上有相同条件律，故 $R_P\gtrsim_{p,\varepsilon}\beta^n$。反方向，先用 $n-1$ 行发现已知坐标，未见项至多一个就精算，否则用最后一个独立动作的分数估计。此规则条件无偏且风险 $O_{M,\beta}(\beta^n)$。

## 5. 只给精确赢家概率的中间预算区间

下证定理 2。$p$ 均匀，$M\ge4$ 为偶数，$2\le D=\lfloor M\varepsilon\rfloor\le M$。令 $t=n/M$。该节的 $H$ 专指先验中的高质量动作个数。

### 5.1 逆纳入上界

$n\le M$ 时对赢家分数直接求样本均值。$n>M$ 时，$a_i=1-(1-q_i)^n$，用无偏估计 $\sum_{i\in S}q_i s_i/a_i$。不同动作纳入指示的协方差非正，协方差矩阵半正定。将标量 $\|s_i\|$ 代入该矩阵的二次型，可知全部非对角贡献的绝对值至多对角和。故风险至多
$$
 2\sum_i\frac{q_i^2}{e^{nq_i}-1}
 =\frac{2}{n^2}\sum_i f(nq_i),\qquad
 f(x)=\frac{x^2}{e^x-1}.
$$
[纳入权重和二次型计算](query_math_review.md)

对 $t\ge1,x>0$ 有
$$
 f(x)\le C\{t^2 e^{-t}+(1-x/t)_+\}.
$$
当 $x\ge t$，用 $(x/t)^2 e^{-(x-t)}\le(1+x-t)^2 e^{-(x-t)}\le C$。当 $x\le t/2$，用 $f$ 有界。当 $t/2<x<t$，用 $\sup_{u>0}u|f'(u)|<\infty$ 和中值定理，该上确界有限可由 $f'(0+)=1$、无穷端指数衰减和连续性看出。再由 $\sum_i(1-Mq_i)_+=M\mathrm{TV}(q,p)\le M\varepsilon\le2D$，得 $O(e^{-t}/M+D/n^2)$。允许偏差时可直接使用已知的 $\mu(p)$。

### 5.2 隐藏低概率动作所在分组的两个先验

令 $m=2\max(1,\lfloor D/8\rfloor)$，则 $m$ 为偶数，$D/8\le m\le D$，$H=M-m\ge M/2$，$H$ 为偶数。分数前后两半取 $\pm1$。对整数 $1\le h\le m/2$，构造两个先验。在 $\theta=0,1$ 下，分别从两个分数组均匀选出 $H/2+\theta h,H/2-\theta h$ 个高质量编号。高质量动作等分 $1-\xi$，剩余动作等分 $\xi$。取 $\xi>0$ 并最终令 $\xi\downarrow0$。只需 $\xi\le m/(2M)$ 即有严格正质量、$\mathrm{TV}(p,q)=m/M-\xi\le\varepsilon$ 且
$$
 \mu_\theta=2\theta h\left(\frac{1-\xi}H-\frac{\xi}m\right),\qquad
 \Delta=\mu_1-\mu_0\asymp h/M.
$$
每张表在采样前固定。两个先验的目标分别恒定。将两先验以相同概率混合，定义判别量
$$
 d=E\left[E[2\theta-1\mid\mathcal D]^2\right]
 =\frac12\int\frac{(dP_1-dP_0)^2}{dP_1+dP_0}
$$
给出
$$
 R_P\ge(\Delta/2)^2(1-d),\qquad
 R_P^{\rm ub}\ge(\Delta/2)^2(1-d)/d. \tag{2}
$$
前式为最小先验风险，后式由居中估计量与后验符号的 Cauchy–Schwarz 不等式，再扣除先验目标方差得到。$P_0,P_1$ 是各自的日志混合律，$d$ 不超过 $\int(\sqrt{dP_1}-\sqrt{dP_0})^2$，也不超过两者的 TV。

概率与参数无关的事件“至少一次低质量编号”对 $d$ 的贡献至多 $n\xi$。条件于全部高质量，先从 $H$ 个匿名位置均匀有放回抽 $n$ 次，再对首次出现的不同位置依次分配随机排列的高质量编号。已见的不同匿名位置数 $K$、所有重复模式、每次回传的高质量概率都不提供参数信息。给定 $K$ 后，观测等价于前 $K$ 个不同高质量编号中正号数 $X$，因为给定 $X$ 后，符号次序和各自符号内出现的编号均匀，且与 $\theta$ 无关。$X$ 服从超几何分布，母体大小 $H$、正号数 $H/2+\theta h$、样本数 $K$。这一步仍利用了全部可见的精确 $q_Y$。

### 5.3 超几何相邻参数的离散平滑界

固定 $K$。设 $P,Q$ 为正号总数 $l,l+1$ 的两个超几何分布，其中 $H/2\le l\le H/2+h-1$。此时 $H-l\ge H/4$，因为 $M\ge8$ 时 $m\le M/4$，而 $M=4,6$ 时 $h=1$。令
$$
 A_x=(H-l)(l+1-x),\qquad
 B_x=(l+1)(H-l-K+x).
$$
由组合数之比，$A_x Q(x)=B_x P(x)$，含仅一边可取的端点。对所有 $P(x)+Q(x)>0$，
$$
 A_x+B_x\ge H(H-K+1)/4,\qquad
 B_x-A_x=(H+1)x-(l+1)K .
$$
故
$$
 \sum_x(\sqrt{P(x)}-\sqrt{Q(x)})^2
 \le\sum_x(P(x)+Q(x))\frac{(B_x-A_x)^2}{(B_x+A_x)^2}
 \le C\frac{K}{H(H-K+1)}. \tag{3}
$$
最后一步中，两分布下 $X$ 方差至多 $K(H-K)/[4(H-1)]$，且 $|E(B_X-A_X)|\le K$，从而分子二阶矩至多 $CH K(H-K+1)$。在 Hellinger 距离上应用三角不等式，差 $h$ 步的平方距离至多式 (3) 右端乘 $h^2$。

令 $Z=H-K$，$u=EZ=H(1-1/H)^n$，$v=\min(n/H,1)$。两个未见指示协方差非正，故 $\operatorname{Var}Z\le u$。若 $u\ge1$，将 $Z<u/2$ 与其补分开，Chebyshev 不等式给 $E(1+Z)^{-1}\le 6/u$，$u<1$ 时用平凡界 1。以 $K/H\le v$ 代入式 (3)，并在高质量条件分支平均，得到绝对常数 $C_1$ 使
$$
 d\le n\xi + C_1 h^2 v/(1+u). \tag{4}
$$
此外，相邻正号数即 $h=1$ 时，还有
$$
 1-d\ \ge\ (1-\xi)^n\,\frac{u}{2(1+u)}. \tag{5}
$$
事实上，$Z\ge1$ 时最多观测 $H-1$ 个编号，增强到刚好 $H-1$ 个时，两个超几何分布在 $X=H/2$ 至少有 $1/2$ 的重叠质量。由总变差单调性，较少观测时也至少如此。又由 $EZ^2\le u+u^2$ 与 Cauchy–Schwarz，$P(Z\ge1)\ge u/(1+u)$。式 (5) 避免了在几乎全部高质量编号已见时使用分母过小的 KL。

### 5.4 匹配两段下界

先取 $J_0=(1+u)/v$。若 $J_0\ge16C_2$，其中 $C_2=\max(C_1,1)$，则取
$$
 h=\min\left\{m/2,\ \left\lfloor\sqrt{J_0/(16C_2)}\right\rfloor\right\}.
$$
有 $h\ge1$，$h\asymp\min\{m,\sqrt{J_0}\}$。代入式 (4) 和式 (2)，在给定 $M,n,m,h$ 后令 $\xi\downarrow0$，得
$$
 R_P^{\rm ub}\gtrsim J_0/M^2,\qquad
 R_P\gtrsim\min\{m^2,J_0\}/M^2 .
$$
此处是对所有严格正分布取上确界，无须估计器在 $\xi=0$ 连续。当 $J_0<16C_2$，改用 $h=1$ 和式 (5)，得两种风险至少为常数乘 $u/M^2$，因为 $u\le16 C_2$。合并两种情况，有
$$
 R_P^{\rm ub}\gtrsim u/(v M^2),\qquad
 R_P\gtrsim\min\{\varepsilon^2,u/(v M^2)\}.
 \tag{6}
$$
这里用到 $m\asymp M\varepsilon$，当 $J_0$ 有界时，$v$ 还有绝对正下界。

若 $n\le M$，$u\asymp M$、$v\asymp n/M$。若 $n>M$，则 $v=1$。此时由联合观测的下界已经有 $\gtrsim D/n^2$，因为 $P$ 的每行资料都可由 $J$ 模拟，且均匀情形 $D/n^2\le\varepsilon/n\le\varepsilon^2$。因此只需在 $e^{-t}/M\ge D/n^2$ 时证明 $u\gtrsim M e^{-t}$。该条件给 $t\varepsilon\le2t^3 e^{-t}\le C$。利用
$$
 \log(1-1/H)\ge -1/(H-1),\qquad
 \frac{n}{H-1}-t=\frac{t(m+1)}{H-1}\le C t\varepsilon ,
$$
得到所需下界。与式 (6) 结合即证定理 2。这里保持指数中的 $1/M$，把指数中任意常数吸收到 $\asymp$ 外会破坏 $n/M$ 增大的区间。

## 6. 独立复核入口

1. 重新验证式 (3) 的端点。$K=H$ 时两个相邻分布的支持没有重叠，右端允许常数。$K=0$ 时两者相同。若误把超几何分布改为独立 Bernoulli，$e^{-n/M}$ 的过渡会丢失。
2. 对 $J$ 在同一 $q$ 上条件化所有赢家与时刻。未见动作的残差按动作独立、同时共享 $T$ 的尺度。把这种条件独立直接当成边缘独立会遗漏相关项。式 (1) 由未见动作平均分数抵消共同均值后成立。
3. 验证 $D=0,1$ 与 $D=2$ 的区别。$D=2$ 若仍坚持每个动作的质量有外加下限，§4.3 的逐预算困难族会受限。固定表或逐项头部上限也可能排除这一构造。
4. 只给赢家噪声坐标时无法重放整行赢家比较。使用有限浮点数、回传舍入概率、随机数相关、生成后择种子、有损日志与主轨迹中复用噪声都需要修改试验。公共噪声的核心假设可用独立合成接口核验，另在小型冻结快照实测，无需先重跑原 0.6B 训练。
5. 独立审稿优先检查式 (2) 对全参数无偏的使用、式 (4) 在固定 $n$ 下的条件化、超几何标签序列的充分性、以及最坏分数表和已冻结模型的差异。已查到的直接先例见[文献对照](../../../literature_notes/route_one_prior.md)。关于首创性的判断仅限于所核资料。

### 6.1 有限样本算术核验

下列独立代码可在 Python 3 运行。式 (3) 中以有理数表达的中间项除以 $K/[H(H-K+1)]$，在 3,190 组超几何参数中的最大值为 $32/7$。额外核对 15,375 组词表与 TV 半径诱导的整数 $D$，检查先验大小与边界。核验仅限于离散恒等式、重叠量和取整条件。全参数范围依赖前文证明。

~~~python
from fractions import Fraction
from math import comb


def probabilities(size, positive, draws):
    choices = comb(size, draws)
    return [
        Fraction(comb(positive, x) * comb(size - positive, draws - x), choices)
        for x in range(draws + 1)
    ]


count = 0
max_ratio = Fraction(0)
for size in range(2, 41, 2):
    for draws in range(1, size + 1):
        for positive in range(size // 2, (3 * size) // 4 + 1):
            first = probabilities(size, positive, draws)
            second = probabilities(size, positive + 1, draws)
            divergence = Fraction(0)
            for x, (p, q) in enumerate(zip(first, second)):
                if p + q == 0:
                    continue
                left = (size - positive) * (positive + 1 - x)
                right = (positive + 1) * (size - positive - draws + x)
                assert left * q == right * p
                assert left + right >= Fraction(size * (size - draws + 1), 4)
                assert right - left == (size + 1) * x - draws * (positive + 1)
                divergence += (p - q) ** 2 / (p + q)
            scale = Fraction(draws, size * (size - draws + 1))
            assert divergence <= 128 * scale
            max_ratio = max(max_ratio, divergence / scale)
            if positive == size // 2 and draws < size:
                assert sum(min(p, q) for p, q in zip(first, second)) >= Fraction(1, 2)
            count += 1
print("Hypergeometric distributions", count, "maximum ratio", max_ratio)

count = 0
for size in range(4, 250, 2):
    for capacity in range(2, size + 1):
        low = 2 * max(1, capacity // 8)
        high = size - low
        assert capacity <= 8 * low and low <= capacity
        assert 2 * high >= size
        assert 2 * high - 2 * low + 4 >= high
        assert size * (low + 1) <= 6 * (high - 1) * capacity
        count += 1
print("Integer boundaries", count)
~~~
