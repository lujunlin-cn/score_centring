# 三种辅助查询的混合成本定理核查

2026-12-16 · TASK-046 · 独立数学交叉核查

核对 [mixed_clocks.md](mixed_clocks.md)，SHA-256 为 E733CCB87E43A6F7D47D3B4A8ADFCB16FF0181DEC2EABBB70DD0F31E9F221EB9。另核对 [clock_packet.md](clock_packet.md)，复核版本 SHA-256 为 5B336D4A95C96102B8874A461D48D9EAAB25F4EB5F0824ACF2C0602B7A0EA883。

**结论。** 固定 $0<x<1$，$B\max_i p_i\to0$，单前缀的 J、P、E 收费独立且单价固定时，原式 (1) 的渐近极小极大常数通过本轮核查。证明显式覆盖了读取已购 J 的全部连续噪声后，再自适应指定 E 的编号。保持三类原始回复和逐参数期望总成本时，允许偏差与逐表无偏的首项相同。固定 Qwen 权重、有限码长和实际服务成本仍须单列。§5 给出混合码字的一个独立推论，含误用反例和修复公式，尚待另一轮独立审核。

## 1. 上界及价格设计

以 $t=\mathrm{TV}(p,q)$，$m_i=\min(p_i,q_i)$，$M=\sum_i m_i s_i$。所有赢家项均值为 $\mu_q-(1-\alpha)M$。给定 J 的各赢家及归一化时钟，总时间补偿取得的共同质量估计的条件均值为 $M$，故其中心化误差和赢家函数正交。P 与另行随机点名的样本独立。E 项在 $p$ 下的被积系数为 $v_i-1+x$，用 $v_i^2\le v_i$ 得到 $x^2+(1-2x)t$。$x>1/2$ 时 E 单项随 $t$ 上升的斜率为负，不能逐项把 $t$ 换成 $x$。合并后，若 $h=(n_J-1)_+$ 且 $d=xn+(1-x)h+n_E$，原式 (3) 的斜率乘 $d^2$ 为

$$
\frac{d^2-x^2n^2}{n}+(1-x)^2 h+(1-2x)n_E
=(1-x^2)h+n_E+\frac{[(1-x)h+n_E]^2}n\ge0.
$$

$t=x$ 时化简为 $x/n+x(1-x)/d$。$n_J=1$ 时只用这一行的赢家，需要删去含 $1/h$ 且权重为零的项。向下取整在大预算下不影响首项。

可行信息坐标 $(a,b)$ 是 J、P、E 三个单位成本点及原点的凸包。目标 $x/a+x(1-x)/b$ 的正象限 Hessian 为正对角。最优设计在边界，取至多两个类型即可。令 $v$ 是下界中固定的内部半径，$(a_*,b_*)$ 是对应最优信息点，取 $h_0=v/a_*$，$l_0=v(1-v)/b_*$。每类接口的方向信息除成本为 $a_i h_0^2/v+b_i l_0^2/[v(1-v)]$，即最优点的负梯度与第 $i$ 个单位成本点的内积。方向导数非负给出各内积至多 $C_v$，最优组合的加权平均为 $C_v$，因此最大值恰为 $C_v$。与原式 (9) 结合后下界也为 $C_v$。只用 J、P 或仅 P 与 E 同价的三个边界均与独立公式相合。

## 2. 后验不变量与交错点名

**包级缩并。** 条件于包时钟 $Y_b=\min_{i\in b}E_iP_b/p_i$，包内最小编号按 $p_i/P_b$ 抽取，其余时钟按 $Y_b p_i/P_b$ 加独立单位指数重建。包内编号与包类别无关。已知包内比例时，P 或 J 赢家的准确概率给出包总质量，E 点名包内任一编号得到相同类别。可先生成包级记录，再由与类别无关的随机数还原全部原子级历史。适用范围包括依据原子级连续时钟选择下一请求。

**赢家之后的双标记。** 给定新赢家、类别和时刻 $T$，未赢包的缩放时间为 $z_j+\mathrm{Exp}(T/(2L))$，不同包独立。对低类包独立抽两个标记，先看标记 0，若出现，则在 $[z_0,z_1)$ 生成截断指数。若仅有标记 1，则在 $[z_1,z_2)$ 生成截断指数。两者都无则在 $z_2$ 以上生成平移指数。该三分布概率为 $r_0,(1-r_0)r_1,(1-r_0)(1-r_1)$。中类只有后两个区间，高类仅有最后一个区间。低类同时产生两种标记时，第二个信息没有进入原始时间。加强实验保留它，原策略仍仅看模拟后的真实时钟。下界分析能在加强记录上进行。

**固定历史下的交换性。** 一池排除已知标签后，已标记为非高的 $D$、其余 $F$，低中高数目为 $l_0,l_1,l_2$。令 $n_0=l_0+l_1$。给定相邻世界的一个参数值和相容历史，自适应策略用相同记录作出的动作选择不给类别排列新增似然。赢家和点名只固定个别标签。给定标记编号集合 $M_1,M_0$，每个相容排列的似然增量为

$$
r_1^{|M_1|}(1-r_1)^{n_0-|M_1|}
r_0^{|M_0|}(1-r_0)^{l_0-|M_0|}.
$$

即使两集合重合，此式仍成立。给定具体标记后，重建连续时间的密度仅取决于标记结果。因此所有相容排列保持等概率。可先从 $F$ 均匀选高类，再从全部非高类均匀选低类。每一步的 $D,F$ 和已知类集合由公共历史给定，分母差只来自各世界的剩余类别数。

**连续多次点名。** 在 $D$ 点名，低类概率为 $l_0/n_0$。在 $F$ 点名，高类概率为 $l_2/|F|$，余下按同样低中比例拆分。设相邻参数中的类别计数差为 $\sigma d_i$。给定同一历史时，两世界中已点名和已赢编号均有相同标签，故剩余计数之差仍恰为 $\sigma d_i$。按原式 (5) 得
$$
I_D=\frac1{\pi_{01}}\left(\frac{d_0^2}{\pi_0}+\frac{d_1^2}{\pi_1}\right)
-\frac{(d_0+d_1)^2}{\pi_{01}^2},\qquad I_F=\sum_i d_i^2/\pi_i .
$$

若 $z=(1/2,1,3/2),\ \pi=(1/4,1/2,1/4),\ d=(-1,1,0)$，则 $I_D=8>I_F=6$。只取 $I_F$ 会低估可选择编号时的信息。原稿已取最大值。其最难方向取 $d_2=h_0/z_2$，并保持端点固定先取预算极限。随后令 $z_0\downarrow0,z_2\uparrow\infty$，两个信息量才趋于同一个 $l_0^2/[v(1-v)]$。这一比较需要不受固定比值上限限制的纯 TV 类。

## 3. 标记编号、计数与期望预算

**标记编号泄露的信息。** 给定标记 1 个数时，先从全部 $n_0$ 个非高包中均匀取无放回样本。给定标记 1 的具体编号后，只增加了这些编号必属非高的约束，低类子集在非高包中仍均匀。第二阶段标记 0 的编号在给定其个数后，边缘上仍按非高包均匀无放回抽取，两个阶段可以选到同一编号。若某轮已抽 $i$ 个编号，尚可入选的确定非高包有 $b$ 个，则下一编号落入它们的概率为 $b/(n_0-i)$，其余均匀取自尚未排除的可选包。两世界分母相差固定整数，故概率差为 $O(b/L^2)$，两率为 $\Theta(b/L)$。以单步 Bernoulli 卡方上界控制平方 Hellinger 距离得到 $O(b/L^3)$。$b=0$ 时直接为零。若某次累计标记数将超过 $W$ 就截停，不读取超限编号。所有已读情况下 $b\le W=o(L)$。逐步 Hellinger 展开用两相邻世界的算术平均次数控制。给定 $T$ 的期望标记个数为 $O(T)$，故编号引入的平均单次代价为 $O(W/L^3)=o(L^{-2})$。

**二项计数和赢家。** 两类计数是独立二项，分别与类别数 $n_0,l_0$ 关联，条件独立在对未知排列积分后仍成立，因为给定排列的两个数量分布与排列无关。跨世界分母变化分别为 $\sigma(d_0+d_1),\sigma d_0$。截停保证 $T\le W=o(L)$，从而触发率趋零，可用[二项边界复核](race_audit.md)中的端点一致界。一次 J 的两池附加信息为
$$
I_C=(z_1-z_0)d_0^2/\pi_0+(z_2-z_1)(d_0+d_1)^2/\pi_{01}.
$$
在赢家步骤，已知包概率相同，$D$ 中每类有 $O(|D|/L)$ 的总质量，贡献到 $4L^2H^2$ 中为 $O(|D|/L)$，故保留 $F$ 的主项 $I_P$ 即可。两步以亲和度的逐层分解相加，得到 $I_J=I_P+I_C$。按原式 (10) 的方向取极限，$I_J$ 中两个信息坐标为 $h_0^2/v$ 和 $l_0^2/[v(1-v)]$。

**期望成本。** 加强记录包含原算法实际使用的全部模拟量，原策略仍只按原始观测行动。在截停前，这一策略在两世界中的各自边缘成本仍受原逐参数约束。截停将后续调用取消，花费只会减少。令 $\mathcal C_t$ 为该步请求单价，根据信息上界和 $\sqrt{ab}\le(a+b)/2$，
$$
H^2(P_k,P_{k+1})\le
\frac{\max_i I_i/c_i+o(1)}{4L^2}
\frac{ E_k\sum_t\mathcal C_t+E_{k+1}\sum_t\mathcal C_t }2.
$$

这里在首次读入时固定策略随机数，之后每步类型和编号是给定共同历史的函数。上式只依赖一阶成本矩。截停额外代价来自三个事件。按参数的期望调用数至多 $B/c_{\min}$，故总次数超限概率为 $O(1/m)$。异常大时钟概率至多 $O(Be^{-W})$。每次 J 在给定过去后有统一有界的期望标记数，由条件期望求和，超限事件概率至多 $O(B/W)=O(1/m^2)$。将估计先投影到该局部子族的目标区间，截停后取区间中点，平方风险增加至多 $O((K/L)^2/m)=O(1/(B\sqrt m))$。因此原期望预算下的下界可使用截停实验，原估计器的无偏性无需保留。

## 4. 限制条件与文案建议

1. §6 末尾宜将“事先查看噪声再决定购买哪个编号的概率”明确为“无需购买当前 J 即可预览本行噪声，预览后再决定是否购买该行、改变分布或复用同一行”。读取已付费 J 后按全部过去噪声选择下一次点名已经包含在式 (1) 的权限内。
2. §3.2 的标记是扩充实验。一个实现若允许独立读取生成隐藏配置的随机源，或允许免费获取其他动作概率，则对应的可行策略类更大。单纯地在相邻世界重复相同的策略选择不足以弥补这些权限差异。
3. 固定半径且 $B\max p_i\to0$ 时各内部类别都有线性数量的包，式 (4)–(8) 的一致余项依赖这个条件。若 $\max p_i$ 较大、每包受 top-k 上限或 TV 随预算缩小，须重新核对。四种风险首项相同未给出有限样本的等式。
4. 先导测量时必须按该接口实际成本核算。J 按行收费，E 按编号收费，P 只给采中编号及精确概率。若硬件对 E 的一次请求可同时返回多项，或者整行重放仅比单项略贵，原三点设计的线性价格需要调整。

## 5. 定长码字能否用于混合预算

### 5.1 直接替换的反例

假定 P、E 仍然给出精确概率，J 改成 [clock_packet.md](clock_packet.md) 的连续时钟和独立公开抖动码字。窗内 $C=rT$，$r\in[e^{-h},1]$ 对数均匀，$E r=\rho$，窗概率为 $w$。此处 $h$ 表示对数量化步长。记

$$
\bar m_i=E_r\min(q_i,rp_i),\qquad \bar M=\sum_i\bar m_i s_i.
$$

若 J 赢家项用 $\mathbf1_W\min(1,Cp_X/E_X)/w$ 代替 $u_X$，它的共同质量期望为 $\bar M$。将 J 的共同质量估计也换为 $\bar M$ 的无偏估计，但 P 和 E 仍在估 $M$，则总偏差为

$$
\left[(1-\alpha)n_J/n-\beta\right](M-\bar M).
$$

取 $p=(1/2,1/2),q=(3/4,1/4),s=(1,-1)$，$h<\log 2$，此时 $M=1/4$，$\bar M=\rho/2-1/4$。若 $n_J=n_P=2,n_E=0,x=1/4$，原权重为 $\alpha=4/7,\beta=3/7$，总偏差恰为 $-3(1-\rho)/28$。该表已满足学习器均值为零。直接将未解码的概率写成 $E_X/C$ 也有 $1/r$ 的随机倍率，不能保留原式 (2) 的无偏证明。

### 5.2 对三类回复统一校正

设 J 时钟和公开抖动连续独立，编码器只能看精确 J 回复及公共抖动，P 和 E 仍能读取真实概率。对 P 和 E 所见 $z=q_i/p_i$，直接计算 $\bar m_i=p_i H(z)$，其中 $a=e^{-h}$，

$$
H(z)=
\begin{cases}
z,&z\le a,\\
[z-a+z\log(1/z)]/h,&a<z<1,\\
\rho,&z\ge1.
\end{cases}
$$

这是 $h^{-1}\int_a^1 \min(z,r)\,dr/r$。P 的赢家项采用 $\bar m_X/q_X$，E 的公共质量项采用 $\bar m_I/p_I$。J 的赢家项采用
$u_X^J=\mathbf1_W\min(1,Cp_X/E_X)/w$，
其给定 $X$ 后的期望为 $\bar m_X/q_X$。窗外 $u_X^J=0$。取 $\gamma=1-\alpha=\beta+\delta$。对 J 另用独立 $k$ 行作先导，计入总费用，正式 $n_J,n_P,n_E$ 不再计入先导。设 $\widehat D$ 为 [码字稿 §3](clock_packet.md) 的先导向量。对每条正式 J 行，估计公共质量

$$
V=\rho\mu_p+\frac{\mathbf1_W}{w}\left[(C/\rho-1)\widehat D-L_s\right].
$$

$L_s$ 取码字稿式 (1) 中的定义。若不使用先导可令 $\widehat D=0$。给定先导，$E[C\mid W]=\rho$ 且 $E[L_s\mid W]=\bar D=\rho\mu_p-\bar M$，故 $E[V\mid\widehat D]=\bar M$。最终估计为

$$
\begin{aligned}
\widehat\mu={}&\frac1n
\left[\sum_{X\in J}(1-\gamma u_X^J)s_X+
\sum_{X\in P}(1-\gamma \bar m_X/q_X)s_X\right]\\
&+\frac{\beta}{n_J}\sum_{J}V
+\delta\left[(1-x)\mu_p+\frac1{n_E}
\sum_{I\in E}(\bar m_I/p_I-1+x)s_I\right].
\end{aligned}
$$

每次出现均计入，权重为零的项删去。只要 $\alpha+\beta+\delta=1$，上述估计对所有表给定主日志和先导后无偏。这里仍须对正式辅助时钟和抖动求期望。实际浮点概率或伪随机复现误差需另行检查。

### 5.3 恢复混合首项的充分条件

固定 $0<x<1$ 和固定的线性成本。码字分辨率 $K\to\infty$，采用码字稿的 $R=K+1$，所以 $h\to0,w\to1,\rho\to1,\operatorname{Var}(r)\to0$。若最优设计中 $j>0$，先取 $k=\lfloor\sqrt B\rfloor$ 行 J 的独立先导，再用剩余成本按原最优比例向下取整。若 $j=0$，直接用原 P、E 规则即可。下界由完整 J 及额外独立随机数可以逐行模拟 J 码字而来。以下核对上界，包括同一 J 行的交叉协方差。

定义 $\bar t=1-\sum_i\bar m_i$，有 $t\le\bar t\le t+1-\rho$。P 赢家项的单行方差迹上界为 $\bar t+(1-\bar t)\alpha^2$。J 赢家因 $(u_X^J)^2\le u_X^J/w$，至多另加 $\gamma^2(1/w-1)$。E 项单行方差迹上界为 $x^2+(1-2x)\bar t$。都只比原界多 $o(1)$。

给定先导 $B_0=\widehat D$，再给定 $T,r,X$，记
$D(r)=\sum_i(rp_i-q_i)_+s_i$，
$Z_1(r)=(r/\rho-1)B_0-D(r)$，
$Z_2(r)=D(r)-r B_0/\rho$。
则

$$
E[V\mid B_0,T,r,X]=\rho\mu_p+
\frac{\mathbf1_W}{w}\{Z_1(r)+(1-T)Z_2(r)\}.
$$

窗外可任意补一个同律独立的 $r$。由 $E[T\mid W]=1$、$v=\operatorname{Var}(T\mid W)\le1$，给定先导后，此条件均值的方差迹恰为

$$
D_{\rm drift}=
\frac{1-w}w\|\bar D\|^2+
\frac1w\left[\operatorname{trCov}_r Z_1(r)+vE_r\|Z_2(r)\|^2\right].
$$

$D(r)$ 的 Lipschitz 常数至多为 1，且 $E\|B_0-\bar D\|^2\le(2t^2+t)/(kw)$。以 $E\|B_0\|^2\le 1+3/(kw)$、$E\|D(r)-\bar D\|^2\le\operatorname{Var}(r)$ 代入，两项均一致趋零，故 $E D_{\rm drift}=o(1)$。条件剩余噪声方差迹的平均至多为 $t/w$，由窗内 $1-e^{-T d}\le Td$ 且 $\sum_i(rp_i-q_i)_+\le t$ 得出。因此 J 的共同质量项单行方差迹至多 $t+o(1)$。

J 赢家项给定 $T,r,X$ 后已确定，和上述条件剩余噪声正交。与 $V$ 的交叉误差绝对值由 Cauchy–Schwarz 界于赢家项标准差乘 $\sqrt{D_{\rm drift}}$，再对先导平均为 $o(1)$。不同正式行给定先导后独立，且各部分条件均值均不依赖先导。合并后，J 的交叉贡献至多为 $2\beta\,o(1)/n=o(1/B)$。$n_J/B\to j>0$ 时，J 方差项可用 $1/n_J$ 代替 $1/(n_J-1)$，差值为 $O(B^{-2})$。故混合上界的一阶常数仍为 $C_x$。

这一推论仅对随预算增长的额外码长、连续随机性、精确 P 和 E、码字由完整 J 资料后处理、单价固定的模型成立。固定 24 位或 32 位的有限样本无偏性在上述理想条件下成立，首项最优性仍需独立证明。如果位数增长导致单位成本变化，须重新计算设计。若 $M\to\infty$ 而总位宽恒定，连赢家编号也未必能容纳。

## 6. 独立二轮有限核验

已在 Python 3.11 执行原 [§6 检验](mixed_clocks.md)，得到三行结果 36、656、2928 和 2052 及 3/4。另作两轮标记的独立检查。固定某池共五个包，先验已经排除编号 0 为高类，条件于两次 J 的赢家均在另一池且时刻给定。第一轮标记后优先选择已排除高类的包点名，若无此类包则点名最小未定编号。再更新第二轮标记，最后核验每个可点名位置的后验概率。对三个初始类别计数向量，穷举相容排列和所有标记集合，与剩余计数递推比较。精确通过 13,152 个两轮历史、36,624 个末次可点名位置。该检查仅覆盖离散标记和选择性点名，连续时钟的模拟及极限信息界仍依赖上文证明。

~~~python
from collections import defaultdict
from fractions import Fraction as F
from itertools import combinations, permutations, product
from math import comb


def choices(pool):
    return [frozenset(items) for k in range(len(pool)+1) for items in combinations(pool, k)]


def binom(n, k, p):
    return comb(n, k)*p**k*(1-p)**(n-k) if k <= n else 0


def masks(row, live):
    candidates = frozenset(i for i in live if row[i] < 2)
    low = frozenset(i for i in live if row[i] == 0)
    for m1, m0 in product(choices(candidates), choices(low)):
        p1 = r1**len(m1) * (1-r1)**len(candidates-m1)
        p0 = r0**len(m0) * (1-r0)**len(low-m0)
        yield m1, m0, p1*p0


def label_law(live, excluded, counts, i):
    high = F(0) if i in excluded else F(counts[2], len(live-excluded))
    if high == 1:
        return (F(0), F(0), F(1))
    low = (1-high)*F(counts[0], counts[0]+counts[1])
    return low, 1-high-low, high


def mark_law(live, excluded, counts, m1, m0):
    # Uniform subsets of the non-high labels, first m1 and then m0.
    n = counts[0]+counts[1]
    def subset_mass(first, group):
        unknown = live-first
        return F(comb(len(unknown-group), counts[2]), comb(len(unknown), counts[2])) / comb(n, len(group))
    return (binom(n, len(m1), r1) * subset_mass(excluded, m1) *
            binom(counts[0], len(m0), r0) * subset_mass(excluded | m1, m0))


def check(pool):
    # Conditional on both J winners lying outside the pool and on both times.
    live = frozenset(range(len(pool)))
    assignments = sorted(set(permutations(pool)))
    initial = [row for row in assignments if row[0] != 2]
    histories = defaultdict(lambda: defaultdict(F))
    for row in initial:
        for first, low, mass in masks(row, live):
            rest = live-low
            excluded = (first | {0})-low
            target = min(excluded or rest)
            known = row[target]
            for second, low2, mass2 in masks(row, rest-{target}):
                key = (first, low, target, known, second, low2)
                histories[key][row] += mass*mass2/len(initial)
    total = probes = 0
    for key, hidden in histories.items():
        first, low, target, known, second, low2 = key
        rest = live-low
        excluded = (first | {0})-low
        after = rest-{target}
        final = after-low2
        last_D = ((excluded-{target}) | second)-low2
        counts = tuple(pool.count(j) for j in range(3))
        prediction = mark_law(live, frozenset({0}), counts, first, low)
        counts = (counts[0]-len(low), counts[1], counts[2])
        prediction *= label_law(rest, excluded, counts, target)[known]
        counts = tuple(c-int(j == known) for j, c in enumerate(counts))
        prediction *= mark_law(after, excluded-{target}, counts, second, low2)
        counts = (counts[0]-len(low2), counts[1], counts[2])
        assert prediction == sum(hidden.values())
        assert len(set(hidden.values())) == 1
        for i in final:
            direct = tuple(F(sum(row[i] == j for row in hidden),len(hidden)) for j in range(3))
            assert direct == label_law(final, last_D, counts, i)
            probes += 1
        total += prediction
    assert total == 1
    return len(histories), probes


r0, r1 = F(1, 3), F(5, 9)
for pool in [(0, 0, 1, 1, 2), (0, 1, 1, 1, 2), (0, 0, 1, 2, 2)]:
    print(pool, check(pool))
~~~

输出如下。

~~~text
(0, 0, 1, 1, 2) (8452, 22220)
(0, 1, 1, 1, 2) (2666, 8698)
(0, 0, 1, 2, 2) (2034, 5706)
~~~
