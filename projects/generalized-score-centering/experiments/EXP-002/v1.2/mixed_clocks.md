# 公开辅助时钟、赢家概率和点名查询的联合成本

2026-12-16 · 路线一 · 单前缀数学候选，待独立复审。承接 [单一联合接口](race_constant.md)、[三种观测的有限预算曲线](joint_disclosure.md) 和 [PR 加点名](hybrid_theory.md)。下文给出三种接口可以任意交错、按不同单价收费时的尖锐首项，并把逐路径硬预算放宽到逐参数的期望预算。

## 1. 一阶成本定理

在同一已访问前缀，主日志已经固定。已知正参考律 $p$ 和给定向量表 $\|s_i\|\le1$，未知行为律 $q$ 为正，$\mathrm{TV}(p,q)\le x$，固定 $0<x<1$。估计 $\mu_q=\sum_i q_i s_i$。允许以下任意一组接口，至少包括一种赢家接口。每次调用在给定历史和选定类型后独立生成。每类单价固定、正且有限。

| 类型 | 一次回复 | 成本 |
| --- | --- | --- |
| J | $E_i$ 独立标准指数，$X=\arg\min_i E_i/q_i$，给出 $X,q_X$ 和整行 $E$ | $c_J$ |
| P | 独立 $X\sim q$ 和 $q_X$ | $c_P$ |
| E | 可按全部已有记录任意指定 $i$ 并读取 $q_i$ | $c_E$ |

允许随机化、提前停止和自适应地决定下一次调用类型与点名编号。J 的时钟在决定本次类型之后才产生。各行的公开噪声独立于主轨迹。$p$ 可本地抽样。风险取策略下确界，再对所有合法 $q$ 和所有**提供给策略的有界分数表**取最坏均方误差。预算 $B$ 可逐条路径限制，或仅要求每一对 $(q,s)$ 的期望总成本不超过 $B$。

**定理。** $B\to\infty$，$p=p_B$ 可变，$B\max_i p_i\to0$。对允许偏差或要求对每个参数无偏、硬预算或期望预算的四种风险，都有
$$
\boxed{
 \lim_{B\to\infty} B R_B=C_x:=
 \min_{\substack{j,r,e\ge0\\ c_Jj+c_Pr+c_Ee\le1}}
 \left\{\frac{x}{j+r}
      +\frac{x(1-x)}{j+xr+e}\right\}.\ } \tag{1}
$$
$j,r,e$ 分别为 J、P、E 的次数除以总成本，禁用的类型取零，正数除零为无穷。下界允许把分数表限制为 $p$ 均值为零的标量表。仅需在 $p$ 质量趋于 1 的子集上满足小原子条件。其他固定假设与 [单一 J](race_constant.md) 相同。

### 1.1 决策含义

令 $a=j+r,\ b=j+xr+e$。每单位成本的可行点由原点和下列点的凸包给出。
$$
 J=(1,1)/c_J,\qquad P=(1,x)/c_P,\qquad E=(0,1)/c_E.
$$
目标 $x/a+x(1-x)/b$ 在正象限严格凸且递减，最优点在朝向两轴正方向的边界，故存在至多使用两类接口的最优分配。可逐条检查点和线段，用一维导数求最小值。这是经典 $c$ 最优设计的几何用法，待审查的理论增量是识别原始观测允许的两个信息坐标，以及证明任意有偏、自适应策略也受该设计支配。

- **只用 J。** $C_x=c_J x(2-x)$。只用 P 时 $C_x=c_P$。只给 P、E 且同价为 1 时，得到 $4x(1-x)$（$x\le1/2$）或 1（$x>1/2$）。
- **J 能否由另外两类替代。** 在本模型的一阶最坏风险上，1 次 J 相当于 1 次 P 加 $1-x$ 次 E 的信息坐标。若 $c_J\ge c_P+(1-x)c_E$，可去掉 J，仍达到最优首项。这是充分条件。该等式属于成本设计，不主张两个观测试验可逐样本相互模拟。
- **只用 J 是否最优。** 当三类都能使用时，充分必要条件为
$$
 \frac{1+x(1-x)}{c_P}\le\frac{2-x}{c_J},
 \qquad
 \frac{1-x}{c_E}\le\frac{2-x}{c_J}.
$$
这是从 J 顶点向其他两点的方向导数非负。缺少某类时删去对应条件。例如只有 J 和 E 时，$c_J/c_E\le(2-x)/(1-x)$ 即全部用 J。若超过这一比值，令 $h=c_J/c_E>1$，取
$$
 j=\frac{1/c_E}{h-1+\sqrt{(1-x)(h-1)}},\qquad
 e=1/c_E-hj .
$$
此时 $b/a=\sqrt{(1-x)(h-1)}$。E 只增强第二个信息坐标，过多 E 会使第一项变大。
- **两组价格的例子。** 若 $x=1/4$ 且单价均为 1，三种资料中的最优首项为 $7/16$，仅 P、E 为 $3/4$，仅 P 为 1。若 $c_J=7/4,c_P=1,c_E=2$，纯 J 成本常数为 $49/64$。三类最优取 $(j,r,e)=(4/9,2/9,0)$，成本常数降至 $3/4$，详见 §6。这里 $x$ 表示未知条件律的半径，不能直接用归档主轨迹上的逐 token TV 均值代入。

## 2. 上界及固定日志的可用公式

记 $t=\mathrm{TV}(p,q)$、$m_i=\min(p_i,q_i)$、$u_i=m_i/q_i$、$v_i=m_i/p_i$。目标是正差项与共同质量项之和，
$$
 \mu_q=\sum_i(q_i-m_i)s_i+M,\qquad M=\sum_i m_i s_i.
$$
实际次数 $n_J,n_P,n_E$ 事先给定，$n=n_J+n_P>0$。令
$$
 h=(n_J-1)_+,\quad d=x n+(1-x)h+n_E,\qquad
 \alpha=x n/d,\quad\beta=(1-x)h/d,\quad\delta=n_E/d.
$$
若仅有一行 J，本构造只使用其赢家资料。三种共同质量估计中，第一种并入全部 $n$ 个赢家，另两种如下。

1. $h>0$ 时，使用 J 的 $n_J$ 行，按 [时钟稿 §2.2](race_constant.md) 取 $a(S)=1$。即 $T_l=E_{l,X_l}/q_{X_l}$，$S=\sum T_l$，$U_i=\min_l E_{li}/T_l$。设 $O$ 为 J 中赢过的动作集合，$d_i=(p_i-q_i)_+$。取
$$
 \widehat M_J=\mu_p-\sum_{i\in O}d_i s_i
 -\frac1S\sum_{i\notin O}
      \mathbf1_{\{U_i<p_i\}}\{1+S(p_i-U_i)\}s_i.
$$
给定所有赢家和 J 的全部时刻，条件均值为 $M$。条件方差迹平均后至多 $t/(n_J-1)=t/h$。它与全部赢家函数的误差正交。
2. $n_E>0$ 时，每次独立按 $p$ 选编号 $I$ 点名，取
$$
 \widehat M_E=(1-x)\mu_p+
   \frac1{n_E}\sum_{I\ {\rm named}}(v_I-1+x)s_I .
$$
该项无偏，且 $E_p v_I=1-t,\ 0\le v_I\le1$，故风险至多 $[x^2+(1-2x)t]/n_E$。

合并得到可实现的统一无偏估计器
$$
 \widehat\mu=\frac1n\sum_{X\ {\rm winner}}(1-u_X+\alpha u_X)s_X
                  +\beta\widehat M_J+\delta\widehat M_E. \tag{2}
$$
为零的权重直接删去对应项。三项的误差互相正交。因 $(1-u+\alpha u)^2\le1-u+\alpha^2u$，
$$
 E\|\widehat\mu-\mu_q\|^2
 \le \frac{t+(1-t)\alpha^2}n
   +\frac{\beta^2t}h+
   \frac{\delta^2[x^2+(1-2x)t]}{n_E}
 \le\frac{x}n+\frac{x(1-x)}d. \tag{3}
$$
第二步把 $t$ 提高至 $x$。右侧上界对 $t$ 的斜率乘 $d^2$ 等于
$$
 (1-x^2)h+n_E+
 \frac{\{(1-x)h+n_E\}^2}{n}\ge0.
$$
最右端在 $t=x$ 化简即得。对 (1) 的最优次数乘 $B$ 后各自向下取整，$h/B\to j$，得到逐实现硬预算且统一无偏的上界。此上界对有限词表依旧有效。它给出最坏表证书，实际误差还包含各方向的抵消。

### 2.1 公共时钟等价的交叉核对

给定 $X,T$，全体输家时钟为 $T q_i+Z_i$，其中 $Z_i$ 为独立标准指数。对全部未赢列，条件于整组赢家和行时刻，
$$
 U_i=q_i+Z_i/S,\qquad Z_i\ {\rm iid}\sim\mathrm{Exp}(1).
$$
只给赢家序列及其概率、总时长和这些 $U_i$，先取独立的 Dirichlet 行比例，再对每个未见列按比例选最低比值所在行，其余行置 $T_lU_i+$ 新的标准指数。已赢列直接使用已知 $q_i$ 重建。条件分布可逐项核对，因此两种记录等价。给定行时刻和赢家的未赢项经单侧补偿后，均值 $S d_i$，方差 $1-\exp(-S d_i)$。除以 $S$ 并用 $E[1/S]=1/(n_J-1)$ 得 §2 所用的界。这也核对了 [joint_disclosure.md §4.1](joint_disclosure.md) 和 [race_constant.md §2](race_constant.md) 中两处关键等价。将未赢列的条件独立换成无条件独立会丢失共用尺度。若行数由观测时钟决定，固定行数的 Gamma 公式不能直接沿用，下面的下界逐行处理。

## 3. 允许针对落选动作点名时的下界构造

一种容易失效的论证是先把所有 J 的信息相加，再对每次 E 套用未读时钟前的类别比例。算法可以选取那些时钟已排除高质量的编号。本节显式计算这种点名的最大增益。

### 3.1 三类分包与截停

取固定内部半径 $0<v<x$、固定 $0<z_0<z_1=1<z_2$，选正有理数使
$$
 \pi_0=v/(1-z_0),\quad \pi_2=v/(z_2-1),\quad
 \pi_1=1-\pi_0-\pi_2>0 .
$$
按 [单一 J §4.1](race_constant.md) 将 $p$ 分为 $2L$ 个已知包，各包 $P_b=1/(2L)+O(\max p_i)$，$L$ 为各 $\pi_j$ 分母公倍数的倍数，$B/L\to0,L\max p_i\to0$。两个符号池各 $L$ 个包。类别 $j$ 的包总行为质量 $z_j/(2L)$，包内按 $p_i/P_b$ 分配。给包内全部动作同一池符号 $\sigma=\pm1$ 作分数。给定非零整数方向 $d=(d_0,d_1,d_2)$、$\sum d_j=0$，设 $A=\sum z_jd_j>0$。环境整数 $k\in[-K,K]$ 下，两池独立均匀置换类别，计数为
$$
 C_{\sigma j}(k)=L\pi_j+\sigma k d_j .
$$
总体严格归一，TV 为 $v+o(1)$，目标为 $kA/L$。若要求 $p$ 均值零，减去 $o(1)$ 常量再除以 $1+o(1)$，目标的差距也只乘 $1+o(1)$。每次 J 的包内时钟可独立压缩成 $\min_{i\in b} E_iP_b/p_i$，给定该值后包内所有其他资料仅依赖已知条件律。P 和 E 也可由包级回复与已知资料模拟。故可以公开分包并在包上计算下界。

为纳入**按每个参数约束期望总成本**，取 $m\to\infty$，使 $m^2B=o(L),\ m\le B^{1/4}$，例如 $m=\min\{(L/B)^{1/4},B^{1/4}\}$。取
$$
 K=\left\lfloor L\,m^{1/4}/\sqrt B\right\rfloor,\qquad
 W=\lceil m^2 B\rceil .
$$
即 $K=o(L)$，$L/(K\sqrt B)\to0$。把估计投影至这条链的目标区间内。分析时截停在总调用次数将超过 $\lceil mB/c_{\min}\rceil$、任一次 J 的赢家时刻大于 $W$，或后述区间标记总数超过 $W$ 的第一时刻。截停时输出目标区间中点。所有参数下截停概率 $O(1/m)$。第一项用 Markov 不等式，第二项用标准指数尾，第三项因每次决定使用 J 后给定过去的预期标记数有统一常数界，详见 §3.3。因此增加的最坏均方误差至多 $O((K/L)^2/m)=o(1/B)$。截停后只需分析允许偏差的估计器。

### 3.2 一次联合查询之后必须保留哪些资料

每池每个包有以下三种状态。

- 类别已知，包括此前赢家、已点名包和必为低类的包。
- 集合 $D$，已排除高类，剩余类别为 0 或 1。
- 集合 $F$，三个类别皆可行。

给定相容历史，类别在所有满足这些约束和每池计数的分配中均匀。设一池尚未确定的各类计数为 $l_0,l_1,l_2$，$n=l_0+l_1$，$d_D=|D|,d_F=|F|$。一种等价生成顺序是先从 $F$ 中均匀选 $l_2$ 个高类，再从全部 $n$ 个非高类中均匀选 $l_0$ 个低类。开始时显然成立。点名和赢家只固定被选包类别。给定自身类别，每个赢家事件的概率只依该包的行为质量。下面对 J 的其余时钟验证同一不变性。

令某次 J 的赢家时刻为 $T$，先读其赢家包并固定类别。已知包所有剩余时钟可直接生成。其余包的 $2L$ 倍比值时钟为 $z_j+\mathrm{Exp}(T/(2L))$。可使用略强的标记试验，给每个尚未确定的包独立地做以下两种标记，给定表和 $T$ 后两类随机数也独立。

1. 所有非高包以 $r_1=1-\exp[-T(z_2-z_1)/(2L)]$ 的概率取得标记 1。
2. 所有低包以 $r_0=1-\exp[-T(z_1-z_0)/(2L)]$ 的概率取得标记 0。

两种标记都可能出现。原始时钟可这样生成。有标记 0 时在 $[z_0,z_1)$ 按截断指数生成时间。否则有标记 1 时在 $[z_1,z_2)$ 按截断指数生成。二者都无时在 $z_2$ 以上按独立平移指数生成。指数无记忆性给出每个标签下正确的原始时钟律。只留下两种标记的编号集合，额外时间可由与类别无关的随机数生成。获得标记 0 的包固定为低类，只有标记 1 时列入 $D$。给定两类总数，任何相容完整分配产生同一对标记集合的概率都是
$$
 r_1^{k_1}(1-r_1)^{n-k_1}r_0^{k_0}(1-r_0)^{l_0-k_0},
$$
$k_j$ 为该池标记数。即使标记有重合，也不改变这一式。归纳得出均匀后验。策略只使用由标记模拟的真实观测即可，故其调用成本仍满足原限制。

### 3.3 记录标记编号的额外代价

每池先报类型 1 标记个数，再按随机顺序报相应编号。其后对类型 0 重复此过程。两池可依次进行。给定历史和 $T$，两个标记数独立，分别服从
$$
 k_1\sim{\rm Bin}(n,r_1),\qquad k_0\sim{\rm Bin}(l_0,r_0).
$$
一次调用两个池的标记总期望给定 $T$ 后至多 $T(z_2-z_0)$，因此均值有统一上限。计数若使累计标记数超过 $W$ 则立即截停，毋需报告其编号。

给定标记 1 数量，从所有 $n$ 个非高包中均匀无放回选择，先前已在 $D$ 的编号必属非高包，能否被标记仍需抽样。其余非高包在 $F$ 中均匀。读过 $i$ 个编号后，令 $b$ 为尚未选中的 $D$ 编号数，下一编号在 $D$ 中的概率为 $b/(n-i)$，在对应集合内均匀。这一轮只暂时移开已经选中的编号。读完后将新排除高类的编号加入 $D$。对标记 0，低类仍均匀分布在 $n$ 个非高包中，均匀抽 $k_0$ 个低类编号的边缘律仍是从 $n$ 个非高包中均匀抽 $k_0$ 个。故同一公式用更新后的 $D$ 再算一次，第二轮可以选到第一轮的编号。

对相邻环境，$n$ 相差至多固定的 $|d_0+d_1|$，$n-i\asymp L$，$b\le W=o(L)$。若 $b=0$，这一项贡献零。否则用 Bernoulli 两率的卡方上界得每个编号的条件平方 Hellinger 距离
$$
 H^2\le C b/L^3\le C W/L^3=o(L^{-2}). \tag{4}
$$
这里 $H^2=\int(\sqrt{dP}-\sqrt{dQ})^2$。乘给定 $T$ 的预期标记数再对 $T$ 平均，仍是每次调用 $o(L^{-2})$，即使偶尔有大量标记。在所有未截停历史上，已知类别数为 $O(mB+W)=o(L)$，故各 $l_j=L\pi_j(1+o(1))$ 一致成立。该控制说明对先前的标记做后验筛选再查询时，不能把每个标记编号直接当作无信息。


## 4. 邻接世界的条件信息与自适应成本

### 4.1 赢家和任意点名

比较 $k$ 和 $k+1$。给定未截停的任一共同历史，对一个符号池，定义
$$
 r^D=(l_0/n,l_1/n,0),\qquad
 r^F=((1-l_2/d_F)l_0/n,\ (1-l_2/d_F)l_1/n,\ l_2/d_F).
$$
这两个向量是给定 $D$ 或 $F$ 中任一包的类别概率。若 $D$ 为空，忽略这项。记 $\Delta$ 为两世界中后一项减前一项，$\pi_{01}=\pi_0+\pi_1$。由 $l_i=L\pi_i+o(L),\ d_D=o(L),\ d_F=L+o(L)$ 以及精确差 $\Delta l_i=\sigma d_i$，
$$
 L\Delta r^F_i=\sigma d_i+o(1),\qquad
 L\Delta r^D_i=
 \sigma\left[\frac{d_i}{\pi_{01}}-
  \frac{\pi_i(d_0+d_1)}{\pi_{01}^2}\right]+o(1)\quad(i=0,1).
$$
$F$ 的第一式也可由 $d_D r^D_i+d_F r^F_i=l_i$ 立即得到。对同类型包，给定符号池和类别后编号均匀。**点名 E** 的单步条件 $4L^2H^2$ 至多 $I_E+o(1)$，其中
$$
 I_F=\sum_i d_i^2/\pi_i,\qquad
 I_D=\frac1{\pi_{01}}\sum_{i=0}^1\frac{d_i^2}{\pi_i}-
 \frac{(d_0+d_1)^2}{\pi_{01}^2},\quad
 I_E=\max(I_F,I_D). \tag{5}
$$
点名已知包没有新信息。$I_D$ 可能大于 $I_F$，故下界要允许专挑这一类包。E 的点名编号可以依赖所有过去的连续时钟。

**赢家 P 或 J。** $F$ 内某一类别的概率为 $d_F r^F_i z_i/(2L)$，$D$ 同理。已确定包的概率在两边相同。将两池对 $F$ 的贡献相加，$D$ 的贡献相对为 $O(d_D/L)=o(1)$，故 $4L^2H^2$ 至多 $I_P+o(1)$，
$$
 I_P=\sum_i z_i d_i^2/\pi_i . \tag{6}
$$
以上比较直接用 $(\sqrt{p'}-\sqrt p)^2=(p'-p)^2/(\sqrt{p'}+\sqrt p)^2$。各 $o(1)$ 对给定内部常量、方向和所有未截停历史一致。

### 4.2 J 的附加信息

赢家之后读时刻 $T\sim{\rm Exp}(1)$，其分布与历史、赢家及真实表无关。截停前 $T\le W=o(L)$，于是 $r_j=o(1)$ 一致。按 [单一 J 的二项距离引理](race_constant.md) 式 (5)，固定整数 $a$ 和 $n_0\asymp L$ 满足
$$
 H^2({\rm Bin}(n_0,r),{\rm Bin}(n_0+a,r))
 \le(1+o(1))a^2r/(4n_0)
$$
对 $r=o(1)$ 一致。两池的两个计数使用 $a=\sigma d_0$ 和 $a=\sigma(d_0+d_1)$。一次 J 的额外 $4L^2H^2$ 至多 $I_C+o(1)$，
$$
 I_C=(z_1-z_0)d_0^2/\pi_0+
       (z_2-z_1)(d_0+d_1)^2/\pi_{01},\quad I_J=I_P+I_C . \tag{7}
$$
这里用 $r_j\le T(z_{j+1}-z_j)/(2L)$ 后平均 $T$，两池各出一半。标记编号部分由 (4) 吸收。对超过标记数的截停只丢弃后继记录，计数本身的距离由上式控制。时刻超限时直接截停，因读时刻本身没有新增距离，这一步也合法。

### 4.3 期望预算下合并条件距离

对任意两个顺序试验，在每一层历史上有
$$
H^2(P_{\rm end},Q_{\rm end})
 =\sum_t\int\sqrt{dP_{<t} dQ_{<t}}\,
     H^2(P_t(\cdot\mid\mathcal D_{<t}),Q_t(\cdot\mid\mathcal D_{<t})).
$$
这是按层相减亲和度得到的恒等式。截停后填充相同空回复。若把有随机长度的调用展开成子步，同一公式也适用于标记计数和编号，给定计数的编号成本可按两边计数的算术均值界住。因 $\sqrt{ab}\le(a+b)/2$，策略内的随机种子可在最初给定，往后按同一历史决定类型。每个类型的界最终只乘两个世界的**平均期望访问次数**。故
$$
 H^2(P_k,P_{k+1})\le
 \frac{B}{4L^2}\left[\max_{a\ \rm available} I_a/c_a+o(1)\right]. \tag{8}
$$
用的是逐参数期望预算，既不要求固定比例，也不要求回复次数有指数矩。

令 $r_*$ 为截停后最坏均方根误差。两环境下估计器均值差 $\Delta$ 满足 $|\Delta|\le H\sqrt{4r_*^2+\Delta^2}$，可从两边均值的中点作 Cauchy–Schwarz。由 $H=o(1)$，沿整个整数链相加只保留两端偏差，得
$$
 \frac{2KA}L\le 2r_*+2K r_*\frac{\sqrt B}L
  \sqrt{\max_{a\ \rm available}I_a/c_a+o(1)} .
$$
再用 $L/(K\sqrt B)\to0$ 并扣回截停代价，得
$$
 \liminf B R_B\ge
 \frac{A^2}{\max_{a\ \rm available} I_a/c_a}. \tag{9}
$$
整数方向可通过有理逼近及共同放大逼近任意实方向。先对固定方向、固定内部参数取完 $B$ 极限，才可逼近方向和内部参数。

## 5. 为什么常数恰好匹配

保持 $v$ 不变，令 $z_0\downarrow0,\ z_2\uparrow\infty$。对任意 $l,h>0$，取
$$
 d_0=-l,\qquad d_2=h/z_2,\qquad d_1=l-h/z_2.
$$
那么 $A\to l+h$。式 (5) 的两种点名信息均趋于同一值，式 (6)–(7) 给出
$$
 I_P\to h^2/v+l^2/(1-v),\quad
 I_E\to l^2/[v(1-v)],\quad
 I_J\to h^2/v+l^2/[v(1-v)] . \tag{10}
$$
这说明在此困难方向上，点名刚刚排除最高类的包不会改善最终一阶常数。若 $z_2$ 受固定上限约束，$I_D$ 与 $I_F$ 未必趋同。

固定 $v$ 替代 (1) 中的 $x$，记单位成本点 $(a_i,b_i)$ 为 $(1,1)/c_J,(1,v)/c_P,(0,1)/c_E$ 中允许的几个点。取最优凸组合 $(a_*,b_*)$，令
$$
 h=v/a_*,\qquad l=v(1-v)/b_* .
$$
则 $h+l=C_v$。由 (10)，第 $i$ 种接口的单位成本信息为
$$
 a_i h^2/v+b_i l^2/[v(1-v)] .
$$
最优点处沿每个顶点方向的导数非负，故每个信息量至多 $C_v$，按最优组合取平均时恰为 $C_v$。最大值即 $C_v$。式 (9) 得 $\liminf B R_B\ge C_v$。固定正 $v$ 的邻域中有至少一种赢家接口可用，最优点远离分母为零的边界，连续性给出 $v\uparrow x$ 时的结论 (1)。

若剔除总质量 $o(1)$ 后才有小原子条件，可在余下子集上作归一化困难族，将剔除部分固定为 $q_i=p_i$。对每行 J，子集竞争给出的时钟足以与从已知外部独立生成的时钟比较并产生原始回复。P 和 E 同样每次至多需调用子集的一次对应接口。子集总质量趋于 1，故下界常数保持。

## 6. 复核、既有先例及应用条件

**算术。** 用六个包、三类各两个、两个已排除高类的包，逐一枚举 36 种相容标签排列。两种标记的条件概率取 $1/5,1/3$。合并出 656 种标记历史，2,928 个可进一步点名的位置。按三类真实排列求和与 (5) 的后验预测逐项相符。另核 2,052 个整数分配和半径下的有限风险斜率。最后用有理数核对 §1.1 的混合单价例。代码使用 Python 3 标准库。

~~~python
from collections import defaultdict
from fractions import Fraction as F
from itertools import combinations, permutations, product
from math import comb


def subsets(items):
    for k in range(len(items) + 1):
        for choice in combinations(items, k):
            yield frozenset(choice)


# Three classes, six packets in one pool. D is already ruled out for the high class.
D = {0, 1}
pool = set(range(6))
free = pool - D
assignments = [
    row for row in set(permutations([0, 0, 1, 1, 2, 2]))
    if all(row[i] != 2 for i in D)
]
r0, r1 = F(1, 5), F(1, 3)
direct = defaultdict(F)
for row in assignments:
    low = {i for i in pool if row[i] == 0}
    nonhigh = {i for i in pool if row[i] != 2}
    for m0, m1 in product(subsets(low), subsets(nonhigh)):
        prob0 = r0**len(m0) * (1-r0)**(2-len(m0))
        prob1 = r1**len(m1) * (1-r1)**(4-len(m1))
        direct[m0, m1] += prob0 * prob1 / len(assignments)
assert sum(direct.values()) == 1
probes = 0
for (m0, m1), mass in direct.items():
    k0, k1 = len(m0), len(m1)
    # Integrate the high-class labels first, then the subset of lows.
    allowed_high = free - m0 - m1
    avoid = F(comb(len(allowed_high), 2), comb(len(free), 2))
    hit_low = F(comb(4-k0, 2-k0), comb(4, 2))
    assert mass == avoid*hit_low*r0**k0*(1-r0)**(2-k0)*r1**k1*(1-r1)**(4-k1)
    compatible = [
        row for row in assignments
        if all(row[i] == 0 for i in m0) and all(row[i] != 2 for i in m1)
    ]
    new_D = (D | m1) - m0
    for i in pool - m0:
        high = F(0) if i in new_D else F(2, len(allowed_high))
        low = (1-high)*F(2-k0, 4-k0)
        predicted = [low, 1-high-low, high]
        for cls in range(3):
            observed = F(sum(row[i] == cls for row in compatible), len(compatible))
            assert predicted[cls] == observed
        probes += 1
print(len(assignments), len(direct), probes)

cases = 0
for i, nj, nr, ne in product(range(1, 10), range(5), range(4), range(4)):
    n = nj + nr
    if n == 0:
        continue
    x, h = F(i, 10), max(nj - 1, 0)
    d = x*n + (1-x)*h + ne
    a, b, c = x*n/d, (1-x)*h/d, ne/d
    assert a+b+c == 1
    for t in [F(0), x/2, x]:
        val = (t+(1-t)*a*a)/n + b*b*t/max(1,h) + c*c*(x*x+(1-2*x)*t)/max(1,ne)
        slope = ((1-x*x)*h + ne + ((1-x)*h+ne)**2/n) / d**2
        assert val + (x-t)*slope == x/n + x*(1-x)/d and slope >= 0
        cases += 1
print(cases)
x = F(1,4)
j, r, e = F(4,9), F(2,9), F(0)
a, b = j+r, j+x*r+e
C = x/a + x*(1-x)/b
ga, gb = x/a**2, x*(1-x)/b**2
assert F(7,4)*j + r + 2*e == 1
assert ga + x*gb == (ga+gb)*F(4,7) == C == F(3,4)
assert gb/2 < C
print(C)
~~~

预期依次输出三行。

~~~text
36 656 2928
2052
3/4
~~~

**已知工具与本稿的证明责任。** 对比限于核过的文献范围。接口定义、公开时钟、单侧误差、控制变量、凸设计各有直接先例。对于 (1) 的量词，须单独处理整个连续时钟记录、基于落选标签的任意点名、期望预算及有偏下界。

| 已知工作 | 与 (1) 的关系 |
| --- | --- |
| Onak 与 Sun，AISTATS 2018，第 1 页的 PR 样本。Canonne 与 Rubinfeld，第 2 页 Definition 1 的 SAMP 与 EVAL。 | 与 P 及 E 相邻。前者每次样本自带概率，后者把指定概率作为查询。这里 J 还揭示所有落选动作的时钟。[Onak 与 Sun](https://proceedings.mlr.press/v84/onak18a/onak18a.pdf#page=1) · [Canonne 与 Rubinfeld](https://arxiv.org/pdf/1402.3835v1#page=2) |
| Chai 与 Wang，2026 年预印本，第 9 页定理 2 与第 12 页定理 4。 | 公开整行伪随机向量与 token 的对照已有全观测水印比例下界。该问题中逐位置行为分布可以变化，本稿多次调用同一未知律，还允许点名并返回精确概率。[原文](https://arxiv.org/pdf/2607.00224v2#page=9) |
| Reiß 与 Selk，第 7–8 页式 (2.3)–(2.4)。He 与 Owen，第 8–9 页式 (10)–(11)。 | 单侧指数补偿和多重重要性抽样已有理论。式 (2) 把赢家与公共质量的三路估计合并。式 (3) 的预算首项能否对任意策略匹配是独立问题。[单侧补偿](https://arxiv.org/pdf/1407.4229v3#page=7) · [权重和控制变量](https://arxiv.org/pdf/1411.3954v1#page=8) |
| Dette 与 Holland-Letz，Annals of Statistics 2009，第 5–8 页定理 3.1、3.3。 | $c$ 最优设计用信息方向导数和边界点的凸组合确定设计，§5 的最后一步是其对角二参数情形的直接代数核对。对原始三类资料得到的条件信息与可用的估计器仍需 §§2–4。[原文](https://arxiv.org/pdf/0911.3801#page=6) |

交叉核查的近邻和原文范围见[路线一文献笔记](../../../literature_notes/route_one_prior.md)。单次实现的服务成本若有起步、重放整行、共享输出头、缓存复用或并行批处理，需要另建代价模型。已购 J 后根据所见时钟点名属于定理覆盖的策略。若可免费预览尚未购买的噪声再决定是否购买该行、改变提议或要求以同一噪声重采，(1) 的策略类需要扩大。若点名的是未处理概率或 J 时钟与主轨迹复用，原上界的无偏性也需重证。实际 Qwen 的 $\max p_i$、词表覆盖和真实成本有待测量。有限检查支持构造的代数一致性，一阶最优结论依赖上述证明。
