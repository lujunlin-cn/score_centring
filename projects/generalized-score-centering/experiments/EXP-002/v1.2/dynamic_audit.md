# 动态副码的一阶下界复核

2026-12-16 · EXP-002 v1.2 · 独立数学复核。审查对象为 [dynamic_lower.md](dynamic_lower.md)，SHA-256 `33dd861b1a3ed91f6cdde34dfd03b2fef0ce73717599819689c1cf3e39596145`。

**判定。** 在逐行恢复原赢家、每行所有编号都占一个基础码位、码本只读公开资料、发送端只能额外读当前赢家概率的条件下，主稿的不等式 (1) 通过本次复核。它证明 $n b_n/M\to0$ 的剩余状态预算存在一阶风险损失。若 $n b_n/M$ 沿某条子序列趋零，同一严格损失沿该子序列成立。达到完整 J 的首项须 $\liminf n b_n/M>0$。[上界](clock_limits.md) §6.4 在 $n b_n/M\to\infty$ 时已提供充分条件。常数量级的中间区仍未决。若改变码位回收、隐藏跨行存储或可否挑选竞赛行的权限，需另论。

## 1. 最强反方检查

| 潜在失效方式 | 核查结果 |
| --- | --- |
| 双方可预览整段时钟，据此把副码集中给疑似赢家 | 对未暴露组，先验位置在与完整旧赢家资料相容的位置上仍均匀。即使已看当前时钟，每个此类位置成为代表的条件概率至多 $2/a$。对暴露组需先删去副码事件再用当前行独立性 |
| 审查者得知代表后，选择副码者也可能知道 | 增强实验只能模拟原决策。必须在原策略上证明命中稀少，再把代表位置给分析者。若直接优化增强实验的码本，(4) 失去依据 |
| 同一隐藏块先后影响多行，累计得分交叉项可能成为主阶 | 所有冲突行的候选块先完整公开，平均 $o(n)$ 个。剩余候选各占独立块。累计信息按顺序条件得分的鞅差计算，允许公开历史决定后续分配 |
| Fisher 信息在罕见事件上可能很大 | 完整候选标签的条件得分逐点至多 $C N_t$，比概率求导再除小概率更稳健。候选个数在固定倍率下四阶矩一致有界，足以吸收稀有副码命中及单行极限的尾项 |
| 收缩先验直接估计的目标与真实随机表目标不同 | 二者的均方根差为 $O(1/\sqrt H)=o(1/\sqrt n)$，由三角不等式转移。固定 $n$ 的附带结论只能对逐表无偏策略用零点信息下界 |
| 不可能获胜的编号可把基础位让给其他编号 | 这会使 $|D_t|\le b_n$ 失效，正是原稿保留不可回收码位条件的原因。[权限反例](limits_audit.md) §5 |

## 2. 参数构造及位置后验

设 $p=p_n$、$M=M_n$、$m_p=\max_i p_i$，$n m_p\to0$。由 $m_p\ge1/M$ 知 $n/M\to0$。取 $\epsilon=m_p+(b_n+1)/M$，则 $n\epsilon\to0$。固定所有倍率与有理类别比例，$D$ 固定。把 $H\asymp\sqrt{n/\epsilon}$ 圆整为 $D$ 的倍数，则 $n/H\to0$ 且 $H\epsilon\to0$。令 $a$ 如主稿。以下两个估计同时成立：

$$
Ha/M\le\sqrt{H(b_n+1)/M}=o(1),\qquad
(b_n+1)/a\le (1+o(1))\sqrt{H(b_n+1)/M}=o(1).
$$

因此可选择 $Ha$ 个 B 编号，余下的 A 区也能切成 $H$ 个非空组。把参考律最小的 $Ha$ 项给 B，确保其质量趋零。B 中每个代表的行为质量却至少为 $(1-\eta)\delta/H$，对充分大 $n$ 严格大于固定非代表质量 $\eta/[H(a-1)]$。这一点是后验相容集合的必要条件。

A、B 组倍率均值分别为 $1-v,v$，两区的活动质量共 $1-\eta$，其余质量恰为 $\eta$。A 区参考质量与活动质量的正差求和为 $E(1-z_A)_++O(\beta+\eta+H m_p)=v+o(1)$。B 区正差至多 $\beta=o(1)$。因此在先固定 $v<x$ 后，所有先验实现都符合 TV 半径，支持严格正。每个块的正负号平衡，A 区对 $E_ps$ 的贡献为 $O(Hm_p)$，B 区至多 $\beta$。中心化并缩放后 $g'(0)$ 也应除以 $1+|E_ps|$，该因子趋于 1。

**给出过去完整概率后还能隐藏哪些位置。** 固定所有类别、独立随机带、所有时钟、旧赢家编号及旧赢家真实概率。任何从未有过赢家的 B 组，旧赢家资料确定同一批获胜时刻 $T_k$。组内所有候选首先满足非代表阈值，因为至少存在一个与旧资料相容的真实代表，且真实代表阈值更高。将该组代表移到 $i$ 不影响任何旧赢家的时刻，当且仅当 $E_{ki}\ge T_k(1-\eta)z_g/H$ 对每个旧行成立。先验上代表与类别及全部时钟独立，给定资料后相容事件的指示函数就是似然，各未赢组的约束分别作用于其代表。因此组内位置后验均匀。对每个固定 $n$，所有可能位置和置换有限，可在同一零测集之外排除所有真实或假想的时间平分。

称赢过或排除超过半数位置的组为暴露组。固定真实表，每个旧行单个 B 编号给出排除证据的概率至多

$$
P(E_{ki}\le z_{\max} T_{k,-i}/H)\le
\frac{z_{\max}}{H(1-q_i)}=O(1/H).
$$

删去编号 $i$ 后的竞争最小时刻与其时钟独立，这解释了上式。所有暴露组的期望数 $O(n)$。集合只由旧行及真实表确定，故下一个真实赢家落在其中的代表上的概率至多 $O(n/H)$，此处已经去掉 $X_t\in D_t$。在其余组中，任一候选位置在给定上述资料下是代表的概率至多 $2/a$，此时 $D_t$ 已固定。因此

$$
P_\theta(B_t)\le C n/H+2b_n/a=o(1).
$$

这条界对所有合法策略成立，对零点邻域内的先验也成立。它只限制命中 B 代表，A 区可以在加强实验里直接给出类别。

## 3. 增强实验、候选与碰撞

**候选不会漏掉真实赢家。** 设 $C_0=z_{\max}/z_{\min}$。给定代表，A 组时钟 $\min_i E_iP_g/p_i$ 和 B 代表时钟都是标准指数，$2H$ 个独立，$U_g=HE_g$。$m=\min U_g$ 的速率为 2。最早的组给出 $T^*\le m/z_{\min}$，候选外所有组的获胜时刻都严格更大。对任何假想的赢家类别，若相应时刻超过 $m/z_{\min}$，最低时钟所在组本身已排除这种解释。其余相容解释对候选外各组均无额外限制。这也解释了为何仅保留候选即可计算似然和得分。

**候选数的高阶矩。** 给定 $m$，$N_t-1$ 条件二项分布的第 $k$ 个下降阶乘矩至多 $[2(C_0-1)m]^k$。$m$ 的所有固定阶矩有限，故 $E N_t^k$ 和 $E[m N_t^k]$ 都一致有界。条件于候选数，组号在两区合计 $2H$ 个位置上均匀无放回。给定代表，各行的候选编号集相互独立且律与具体代表位置无关。

**逐行标记。** 给定候选数，行内同块碰撞概率至多 $\binom{N_t}2(D-1)/(2H-1)$，跨两行至多 $DN_tN_u/(2H)$。乘 $N_t$ 后再按行求和，冲突行总候选个数期望 $O((n+n^2)/H)=o(n)$。仅需这个数量级，整批无冲突概率可以很低。非代表最小时刻独立且速率 $\eta$，可能击败活动项的行另行标记，候选总数期望至多 $n\eta E[mN_t]/[z_{\min}(1-\eta)]=o(n)$。标记只读代表和时钟，独立于块标签。预先公开所有标记行的候选所触及的全部块的完整类别，已足以恢复标记行的赢家和其概率。每块的完整得分是固定有限指数族的有界变量，信息只需按不同块累加，期望额外信息为 $o(n)$。

**顺序模拟。** 初始资料中公开代表和标记块。每一步模拟时，先把公开带和已经模拟成功的原始记录交给原决策函数，由它计算 $D_t$。未标记的 A 赢家一律额外公开类别，B 赢家只在副码事件额外公开类别。单个可用码字的赢家只需编号即可决定原回复。有多码字时，公开类别和已知代表、组内比例即可重建 $q_X$ 并执行编码。递推给出整个原记录。原始编码器未收到加强资料，这一点对应用上一节的界至关重要。条件于 $\theta$、初始资料和增强历史，每个未标记行的各个候选标签属于不同独占块，仍遵循各自块的原边缘分布。

## 4. Fisher 信息和极限

令 $\mathcal H$ 表示增强历史及初始资料。当前行候选标签完整得分为 $S$，基础观测为 $Z$，带副码揭示的观测为 $Z'$。分别对联合概率中的有限标签求和即可得到条件得分是 $E[S\mid Z,\mathcal H]$ 和 $E[S\mid Z',\mathcal H]$。由条件投影

$$
I(Z'\mid\mathcal H)-I(Z\mid\mathcal H)
=E\big[(E[S\mid Z',\mathcal H]-E[S\mid Z,\mathcal H])^2\mid\mathcal H\big].
$$

仅在 $B_t$ 对应的单元发生细分，且 $|S|\le C N_t$。对未标记行取期望，信息增量至多 $4C^2(E N_t^4)^{1/2}P(B_t)^{1/2}=o(1)$。剩余历史的变化不会额外引入参数导数，因为在每个固定历史上原编码器是与 $\theta$ 无关的核。条件得分跨行均值为零，交叉期望为零，故可逐行合计。

为处理“未标记行”带来的选择，构造候选类别独立取单块边缘的虚拟行，忽略非代表。在未标记行上它恰好有基础信息；因为其他行的虚拟信息非负，求和上界可去掉标记指示。给定最小值，截断至候选数不超过 $J_0$ 时，候选位置的二项过程趋向两个独立速率 1 的 Poisson 过程，符号在固定候选个数下由平衡池抽样趋于独立公平。所有候选倍率类别为有限集合。对于每个固定候选数及无平分的空间配置，可能的严格次序关系有限；每个可到达的观测单元由正边缘概率的有限项组成，故信息在 $\theta=0$ 邻域一致连续。删去候选数超过 $J_0$ 的尾部成本至多 $C E[N_t^2\mathbf1_{\{N_t>J_0\}}]\le C E N_t^4/J_0^2$。先令 $n$ 增大、再令 $J_0$ 增大，就能对 $|\theta|\le n^{-1/4}$ 统一取信息极限。所有矩界的常数在此时固定 $D,L,R,\zeta,\delta$，不能交换极限。

## 5. 信息损失和风险常数

零点下每个块内给定某一候选类别后，其余系数的均值为 $-a_{rj}/(D-1)$。块中符号总和为零，故边缘得分系数确为 $c_D\sigma_g a_{rj}$，$c_D=D/(D-1)$。$g'(0)$ 由组倍率乘斜率求和，B 区项是 $(v-\delta)h/v$。固定 $D$ 下所有块独立，$\sup\operatorname{Var}\mu=O(1/H)$。

把极限单行得分除以 $c_D$。若赢家类别也可见，时刻 $T$ 由公开 $U$ 和赢家类别确定。每区独立缩放后各类别的点强度为 $z_{rj}\pi_{rj}$，总和为 1。给定真实 $T$ 和赢家类别，落选点在原空间的强度为 $F_r(U/T)$。后验得分为 $\sigma D_r/F_r$。公平符号消去不同点间的交叉项，完整信息等于主稿 (6)。A 区赢家和落选两项相加为

$$
\zeta l^2/\pi_{A0}+l^2/\pi_{A1}+(1-\zeta)l^2/\pi_{A0}
\longrightarrow l^2/[v(1-v)] .
$$

B 区两段落选积分的长度 $O_R(L)$，被积函数 $O_R(1/L^2)$，赢家项趋于 $h^2/v$。这里先保持 $v,R,\lambda$ 固定。

**后验赔率。** 在基础记录里给出 B 赢家编号而隐藏其类别。给定全部时钟，类别后验质量正比于 $\pi_{Bj}\prod_{g\ne X}F_{r_g}(U_g/T_j)$，没有额外的 $z_j$ 因子。乘 $z_j$ 的时机是积分掉公开时钟后计算真实类别获胜概率。对后验方差，只保留两个高倍率的最小组内离差，其值为

$$
\frac{w_2w_3}{w_2+w_3}(\Sigma_2-\Sigma_3)^2 .
$$

将 $w_2$ 吸收到真实类别为 2 的联合积分，余因子为 $w_3/(w_2+w_3)$。在解释 2 的 $(T/R,T)$ 内，A 区落选点的数目均值为 $T(1-1/R)\pi_{A0}$。因 $\zeta<1/R$，这些点的得分差系数绝对值均为 $l/\pi_{A0}$。解释 3 放松所有落选限制，区间内每个点给出 $1/\pi_{A0}$ 的赔率增益。点数非零即得主稿的赔率下界，点数为零时可令贡献为零。后验赔率不依赖公平符号，所以额外点的得分无法在对符号取平方期望后抵消该贡献。合并得损失至少

$$
\lambda\,(1-1/R)\frac{1-\lambda}{1-\lambda+R\lambda v}\,l^2 .
$$

对 $\lambda$ 求导得到 $\lambda=(1+\sqrt{Rv})^{-1}$。收缩余弦平方先验的信息为 $\pi^2\sqrt n$。底层有限隐藏状态的概率在零点附近为正，给定隐藏状态后的观测核与 $\theta$ 无关，因此无需对随参数移动的时钟支持求导，积分分部合法。估计 $g$ 的均方根下界经 $O(1/\sqrt H)$ 误差转移给 $\mu$。信息和导数中的 $c_D^2$ 恰好约去，得

$$
\liminf nR_n\ge\sup_{h,l>0}
\frac{(h+l)^2}{h^2/v+[1/(v(1-v))-c_R(v)]l^2}
=v+\frac{v(1-v)}{1-c_R(v)v(1-v)} .
$$

先后取固定倍率和置换块下的样本极限、倍率端点及有理逼近、$v\uparrow x$。例如 $x=1/4,R=4$ 下界为 $439/988$，与 J 的 $7/16$ 相差 $27/3952$。若还要优化 $R$，取 $y=\sqrt R$，最大化 $c_R(x)$ 的唯一 $y>1$ 满足 $y^3-2y=1/\sqrt{x}$。在 $x=1/4$ 时 $R\approx3.130395$，保证下界约 0.444487。这个常数衡量最坏风险间距下界，不能直接代入已有训练的平均 TV。

固定 $n$ 时，记码位数为 $b(n,M)$，需令 $\max p_i\to0$、$b(n,M)=o(M)$。若要求逐表无偏，直接在 $\theta=0$ 下对期望求导并扣除 $\operatorname{Var}_0\mu$ 即得同样的下界。对有偏的固定行数问题，收缩先验代价不会按同一方式消失，这个推广未证。

## 6. 有限反例搜索及精算

以下代码可用 Python 3.11 直接运行，仅用标准库。第一段固定两行无平分的公开时钟，枚举 $4^8$ 种 B 代表赋值，检查五种第一行完整历史下的相容集和后验均匀性。第二段核对块内边缘修正及条件信息细分，并按第一行公开单元动态改变第二行副码的赢家编号。精确结果为 65,536 张代表表、5 种历史、8,192 次第二行命中、25 个联合单元、跨行得分乘积期望 0、首行信息增量 $2312/71001$。有限枚举只复核局部事实，极限和统一可积性按上述数学论证。

~~~python
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import permutations, product
from math import prod

# D=H=8, eta=1/8, a=4, v=7/16, zeta=1/8,
# delta=1/12, L=9/8, R=5/3. Integer masses in units of 1/1536.
counts = (14,) * 6 + (189, 315)
base = (21, 168) * 4
ranges = [range(8 + 4*g, 12 + 4*g) for g in range(8)]
clock = [[10000*((11*i + 17*k + 7*(i % 4)**2) % 43 + 4) + i
          for i in range(40)] for k in range(2)]
rates = sorted(set(base + counts + (8,)))
for row in clock:
    assert len({F(row[i], r) for i in range(40) for r in rates}) == 40 * len(rates)
order = [{(i, r): z for z, (_, i, r) in enumerate(sorted(
            (F(row[i], r), i, r) for i in range(40) for r in rates))}
         for row in clock]
def winner(t, q):
    return min(range(40), key=lambda i: order[t][i, q[i]])

passes = set()
records = defaultdict(Counter)
events = 0
for hidden in product(*ranges):
    q = list(base) + [8] * 32
    for i, weight in zip(hidden, counts):
        q[i] = weight
    assert sum(q) == 1536
    first = winner(0, q)
    second = winner(1, q)
    history = (first, q[first])
    # D uses only previous public output and public clocks.
    announced = int(first == 36 and q[first] > 8)
    chosen = min((i for i in range(8,40) if i != first),
                 key=lambda i: clock[1][i] + announced*clock[0][i])
    passes.add((first,chosen))
    events += int(second == chosen and chosen in hidden)
    records[history].update(hidden)

for (i, rate), freq in records.items():
    mass = sum(freq.values())//8
    for indices, high in zip(ranges, counts):
        if i in indices:
            continue
        valid = [j for j in indices if clock[0][j]*rate >= clock[0][i]*high]
        assert valid and all(freq[j]*len(valid) == mass for j in valid)
        assert all(freq[j] == 0 for j in indices if j not in valid)
assert len({r for _,r in passes})>1
print('representative worlds',4**8,'histories',len(records),'events',events)

# Virtual noncollision rows. One A and two B candidates, each in an independent block.
pA, pB = (F(1,2), F(1,2)), (F(3,4), F(1,8), F(1,8))
zA, zB = (F(1,8), F(1)), (F(1,12), F(9,8), F(15,8))
dA, dB = (-F(1,3), F(1,3)), (-F(1,4), F(1,8), F(1,8))
for probs, slopes in ((pA,dA), (pB,dB)):
    multiset = [j for j, p in enumerate(probs) for _ in range(int(8*p))]
    worlds = set(permutations(multiset))
    score = lambda labels: sum((1 if i < 4 else -1)*slopes[j]/probs[j]
                                for i,j in enumerate(labels))
    for j, p in enumerate(probs):
        affected = [score(seq) for seq in worlds if seq[0] == j]
        assert sum(affected)/len(affected) == F(8,7)*slopes[j]/p

def cells(values, signs, extra):
    laws = (pA, pB, pB)
    levels = (zA, zB, zB)
    directions = (dA, dB, dB)
    result = defaultdict(lambda:[F(0),F(0)])
    for labels in product(range(2),range(3),range(3)):
        times = [values[i]/levels[i][j] for i,j in enumerate(labels)]
        assert len(set(times))==3
        leader = times.index(min(times))
        signal = labels[leader] if leader == 0 or leader in extra else -1
        mass = prod(laws[i][j] for i,j in enumerate(labels))
        slope = F(8,7)*sum(signs[i]*directions[i][j]/laws[i][j]
                          for i,j in enumerate(labels))
        cell = result[leader,signal]
        cell[0] += mass
        cell[1] += mass * slope
    assert sum(p for p,_ in result.values()) == 1
    assert sum(s for _,s in result.values()) == 0
    return result

def information(cells):
    return sum(s*s/p for p,s in cells.values())

def refine(v,s,candidate):
    bare = cells(v,s,())
    split = cells(v,s,(candidate,))
    full = cells(v,s,(1,2))
    assert information(bare) <= information(split) <= information(full)
    p,d = bare[candidate,-1]
    gain = sum(m*(r/m-d/p)**2 for (i,j),(m,r) in split.items() if i==candidate)
    assert information(split) - information(bare) == gain
    return split, gain

first, g1 = refine((11,13,17),(1,-1,1),1)
joint, cross, expected = {}, F(0), information(first)
for a,(p,d) in first.items():
    second, g2 = refine((7,11,5),(-1,1,-1),1+(sum(a)%2))
    expected += p*information(second)
    for b,(w,e) in second.items():
        joint[a,b] = (p*w,d*w+p*e)
        cross += d*e
assert cross == 0 and information(joint) == expected
print('joint cells',len(joint),'cross score',cross,'first gain',g1)
x = F(1,4)
c = F(3,16)
lower = x + x*(1-x)/(1-c*x*(1-x))
print('lower',lower,'J',x*(2-x),'gap',lower-x*(2-x))
~~~
