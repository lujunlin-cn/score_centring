# 共享指数时钟的风险常数核查

2026-12-16 · TASK-046 · 独立数学交叉核查

审查对象为 [race_constant.md](race_constant.md)，原文件 SHA-256 为 E1B12DDDAB75E819F08733B8E67CA276A7ED73C65A46FB0A1AF253EDCFBBEADB，Git blob 为 eb8db5035dab125d1730bf6ac97c0df09ee98627。相关比较见 [joint_disclosure.md](joint_disclosure.md) 和 [hybrid_theory.md](hybrid_theory.md)。

**审查结论。** 在 $0<\varepsilon<1$ 固定、$n\max_i p_i\to0$、严格正概率、整行连续时钟及赢家真实概率同时可见的条件下，允许有偏和逐表无偏的首项常数均为 $\varepsilon(2-\varepsilon)$，原证明通过本轮数学复核。估计对象限于给定主日志的中心项。固定模型误差、训练效率及首创性均须额外证据。本文 §4 给出收缩半径的反例及独立补足推导。该补足部分尚待另外复核。

## 1. 最小修订建议

| 位置 | 复核结论与建议 |
| --- | --- |
| §2.1 | 明确完整的充分统计量是有序的各行赢家编号及赢家概率、$S$、每个未赢动作的 $U_i$。若只保留赢家集合，须另保留重数或等价信息。可以按条件 Dirichlet 律恢复每个 $T_a/S$。|
| §2.4 | $a(S)=1$ 的先导版本要求剩余 $n-\lfloor\sqrt n\rfloor\ge2$，即 $n\ge3$。小预算直接使用 §2.3。|
| §4.3 | 建议写明区间内编号等概率性来自对未知类别位置置换积分。给定一张已经固定的真实表时，类别位置不可再当作交换样本。|
| §4.4 | 建议将原估计器先在一维子族投影，再定义只在好记录还原全实验的截停估计器。端点只需加两次均方根误差，截停概率不必乘 $K$。|
| §5 | 固定半径后再令其减小的比值有明确量词。若半径与预算同时变化，须另给条件，见 §4。|

## 2. 等价实验、补偿和上界

**完整回传的双向模拟。** 固定 $q$。单行赢家 $i$ 和最小值 $T=t$ 的联合密度为 $q_i e^{-t}$。给定赢家和最小值，对每个未赢动作 $j$ 都有 $E_j=tq_j+Z_j$，$Z_j$ 独立、速率 1。多行下，给定全部 $T_a$ 和赢家，从未赢的列 $i$ 满足

$$
U_i-q_i=\min_a Z_{ai}/T_a\sim \operatorname{Exp}(S),\qquad S=\sum_a T_a.
$$

单列最小行选择概率 $T_a/S$，且与最小值独立。不同列相互独立。给定 $S$ 时，$T_a/S$ 的联合律为 $\mathrm{Dirichlet}(1,\ldots,1)$，因各未赢列的条件分布仅依赖总和 $S$，给定所有 $U_i$ 后这个比例律仍相同。恢复行时，未赢列在最小行设为 $T_aU_i$，其他行加独立速率 1 的指数变量。赢过的列由给出的 $q_i$ 恢复，在获胜行取 $T_aq_i$，其余行加独立指数变量。所有模拟只用可见量。若采样器逐行公开一个有限随机种子，须验证它确实重现所需时钟的联合分布。

**包级缩并。** 每个动作所在包的条件比例为 $w_i=p_i/P_r$。该包时钟 $\min_i E_i/w_i$ 独立为单位速率指数。包内最小编号按 $w_i$ 取样，给定包时钟后其他原始时钟按同样的平移指数方式恢复。原子赢家的精确 $q_i$ 和已知 $w_i$ 的比值确定整个获胜包的质量。只在赢过的包上需要该质量。所有落选包也能恢复其内部时钟，无需知道其行为质量。

**一侧校正的风险。** 对 $x\ge0$ 和单位速率指数 $Z$，直接积分给

$$
E[\mathbf1_{Z<x}(1+x-Z)]=x,\qquad
E[\mathbf1_{Z<x}(1+x-Z)^2]=x^2+1-e^{-x}.
$$

给定赢家和 $S$，赢过的列采用 $Sd_i$，从未赢的列用上式估计，故给定二者后的校正均值严格为 $a(S)D$。它只依赖 $S$，而赢家项只依赖赢家，所以两项协方差为零。给定记录前，各未赢指示相关，式 (3) 先计算条件方差再对记录积分，顺序正确。用 $m_i^2/q_i\le m_i$、$\sum_i m_i=1-t$，以及 $E[1/S]=1/(n-1)$ 得 §2.4。单行取 $a(S)=S$，上界在 $\gamma=(1-\varepsilon)/(1+\varepsilon^2)$ 处化为 $2\varepsilon/(1+\varepsilon^2)$。

一个可直接使用的有限预算判断是 $a(S)=1$ 产生的集中预算上界
$1-(1-\varepsilon)^2/(1+\varepsilon/(n-1))$，
其值按 $n$ 归一。它与单行规则平均后的上界
$1-(1-\varepsilon)^2/(1+\varepsilon^2)$
比较，前者更小时恰有 $n>1+1/\varepsilon$。此处只比较证明得到的两个上界。精确表上的风险次序仍由式 (3) 判断。

## 3. 下界的关键检验

### 3.1 赢家与未命中区间

在每个符号池中先随机置换类别，再产生赢家。任意已知赢家历史的似然只含那些已获胜包的质量及重数，故剩余类别在未见编号中仍均匀置换。已见编号复赢概率在相邻世界相同。对新赢包类别给出的 $H^2$ 系数为 $1/4$，两池共同贡献 $I_X/(4L^2)$。

给定一池赢家和 $S$，把未赢包的观测按 $(z_0,z_1,z_2)$ 的有序间隔分桶。首次间隔只有类别 0 能进入。已进入的每项在后续所有间隔都被剔除。进入第二间隔前，未进入的类别 0 和新开始的类别 1 具有相同的剩余等待律，第二间隔的可进入总数恰为
$C_0+C_1-r_0-r_1-K_0$。
在给定前一个间隔的编号与连续时间后，剩余编号关于候选类别的条件似然只取决于尚存的各类总数。均匀置换先验与此似然共同保证给定计数的到达编号集合均匀。区间内到达时间为共同的截断指数。最后一个半无限间隔中的剩余编号都具有相同指数等待律。因而原稿的逐段二项式读取没有遗漏任何连续信息。相邻环境参数 $b$ 改变时，以同一历史中已观察的 $r_j,K_j$ 作扣除，二项试验次数差恰是累计方向 $D_j^*$。

### 3.2 二项边界和常数

对 $X\sim\mathrm{Bin}(N+1,r)$，相邻两律的密度比 $Z$ 在最右端可为零。由于
$E(1-Z)^2=r/[(N+1)(1-r)]$
且二项中心四阶矩 $3[(N+1)r(1-r)]^2+(N+1)r(1-r)[1-6r(1-r)]$，原稿四阶上界即得。对 $Z\ge0$，

$$
\left|\frac1{(1+\sqrt Z)^2}-\frac14\right|
= |1-Z|\frac{3+\sqrt Z}{4(1+\sqrt Z)^3}
\le \frac34|1-Z|.
$$

因此式 (5) 的相对误差可取 $O(r+\sqrt{r/N}+1/N)$，包含 $Nr\to0$。固定整数次差用距离三角不等式，允许每步支撑端点不同。本文 $H^2$ 是平方根密度差的平方积分，未带 $1/2$ 因子。式 (6) 的两均值中点减法与 $1/4$ 系数匹配。

### 3.3 截停、极限顺序与最难方向

每步距离上界只需对尚有共同支持的历史成立。给定 $S\le n+n^{3/4}$，各有限间隔的计数期望为 $O(n)$，截停阈值常数允许依赖三个固定数值。截停概率为 $o(1/n)$。在一维有界分数子族上，截停时强制估计零，增加的平均平方损失至多为截停概率。原始赢家和未赢时钟资料在好事件上按 §2 全部可恢复。对截停实验的估计器，无需其无偏性。相邻均值差求和前后只扣两个端点偏差，所以即使 $L$ 增长极快也不会放大这项截停代价。

给定有限正的三个值、内部 $v$ 和固定整数方向，先取 $n\to\infty$，然后逼近实方向，最后取 $z_0\downarrow0,z_2\uparrow\infty,v\uparrow\varepsilon$。此时
$I_X\to v+v^2(1-v)$，
$I_E\to v(1-v)^2$，
$A\to v(2-v)$。
从而 $A^2/(I_X+I_E)$ 的极限确为 $v(2-v)$。直接设 $z_0=0$ 会引入支撑变化，应保留内部逼近。对于被剔除的小质量集合，原稿 §4.6 让子集先独立竞赛，另行生成被剔除时钟，再按实际时间比较。这是从较强子实验到原实验的模拟，方向正确。

## 4. 半径随预算减小时

本节是独立核查中的额外推导，固定半径正文无需依赖它。记 $e=\varepsilon_n\downarrow0$、$p_*=\max_i p_i$。

### 4.1 两个反例

- 若 $ne\to0$，输出 $\mu_p$ 使允许偏差的风险至多 $4e^2$，故 $nR_n/e\to0$。
- 取均匀 $M=n^2$ 和 $e=n^{-4}$。此时 $np_*\to0$。只用赢家的规则 $\mu_p+n^{-1}\sum_a(1-p_{X_a}/q_{X_a})s_{X_a}$ 逐表无偏，且
$$
nR_n^{\rm ub}\le\sum_i \frac{(q_i-p_i)^2}{q_i}
\le\frac{2e^2}{1/M-e}=o(e).
$$
末步用正负差之和各不超过 $e$。因此无偏结论也不能只凭 $np_*\to0$ 推到所有收缩半径。

### 4.2 可恢复原一阶比例的充分条件

**候选补充结论。** 在 $np_*\to0$ 下，若 $ne\to\infty$，则
$nR_n/e\to2$ 且 $nR_n^{\rm ub}/e\to2$。
若再有 $p_*=o(e)$，则无偏结论允许 $ne$ 有界或趋零。两条上界直接由 §2.3 得出。

**包和三类概率。** 两种条件均允许选 $L$ 使
$n/L\to0,\ L p_*\to0,\ Le\to\infty$。
例如取 $\sqrt{\max(n,1/e)/p_*}$ 并取整。取原稿的 $2L$ 近等质量包，改用
$$
\alpha=1-2Lp_*,\qquad
b_r=P_r-\alpha/(2L)\ge0,\qquad
Q_r=b_r+\alpha z_j/(2L)
$$
作为第 $r$ 包的行为质量，包内仍按 $p_i/P_r$ 分配。取固定有理 $z_0\in(0,1)$ 和整数 $z_2>1$，保持 $z_1=1$。固定 $\kappa\in(0,1)$，取 $v\le\kappa e$ 且 $v\sim\kappa e$，使原稿各 $L\pi_j$ 为整数。因 $Le\to\infty$，可令 $Lv$ 向下取满足两个固定整除条件的最近公倍数。此时所有排列总质量精确为 1，TV 精确为 $\alpha v$。这项调整避免 $O(Lp_*)$ 的分包相对误差大于半径。

**相邻世界距离。** 取固定方向 $d=(-z_2,z_2-1,1)$，$A=(1-z_0)z_2+z_2-1$。对整数环境索引 $|b|=o(Le)$，用原稿的对向类别计数。正负池有固定基底质量差，目标的相邻差为 $\alpha A/L$，若作 $p$ 中心化再乘 $1+o(1)$。把每次赢家的来源额外揭示。以概率 $\alpha$ 从抽样质量 $z_j/(2L)$ 选包；其余从已知 $b_r/(1-\alpha)$ 选包。均披露该包的实际质量与类别。这一加强试验能产生真实记录。各新类别概率在首类来源中按 $z_j$ 加权，在次类来源中为剩余类别的普通比例。对共同历史，次类来源每次选到新包的条件平方 Hellinger 增量至多
$(1+o(1))\sum_j d_j^2/(4L^2\pi_j)$。
它以概率 $1-\alpha=o(1)$ 出现，故贡献为 $o(n/(L^2e))$。未赢包读出 $U_r$ 后改用
$(2L/\alpha)(U_r-b_r)$，
于是对应的位移为 $z_j$，指数速率为 $S\alpha/(2L)$。各区间参数比较与原稿一致。

为使 $H^2$ 的尾误差小于 $n/(L^2 e)$，令 $m=ne,\ D=Le$，稀有类别新赢家数或首个区间的到达数超过
$K_0=D^{3/4}(1+m)^{1/4}$
即截停。$K_0=o(D)$。新类别在任何历史中的稀有概率至多 $C e$，因每池剩余总数至少 $L-n$。因此稀有新赢家数由 $\mathrm{Bin}(n,Ce)$ 控制。首个区间的到达数给定 $S$ 时由 $\mathrm{Pois}(C e S)$ 控制，可对每个到达指示使用同一速率的泊松计数耦合。若 $m\ge1$，两种随机变量的一次指数矩至多为 $\exp(C' m)$，后一项用 Gamma 指数矩得到。故超限概率 $\le\exp(-K_0+C'm)=o(m/D^2)$。若 $m<1$，两者第四下降阶乘矩均为 $O(m^4)$，超限概率为 $O(m^4/K_0^4)=o(m/D^2)$。对 $S>\sqrt{nL}$ 也截停，其概率至多 $2^n\exp(-\sqrt{nL}/2)=o(n/L^2)$。第二个有限区间是最后有差异的步骤，它的回复次数由前面的历史决定，故无需限制其输出计数。

在未停止的历史上，稀有类别剩余数为 $L\pi_j(1+o(1))$，普通类亦如此。对每个给定 $S\le\sqrt{nL}$，区间成功率是 $o(1)$，式 (5) 的余项一致成立。把区间距离上界中的 $S$ 按其公共 Gamma 律积分，用 $E S=n$。两种世界在坏记录上的平方 Hellinger 贡献至多两边坏事件概率之和，故上述 $o(m/D^2)$ 允许直接对完整记录比较，无须改变原始估计器的无偏性。得到
$$
H^2(P_b,P_{b+1})
\le(1+o(1))\frac{n}{4L^2}(I_X+I_E).
$$

**下界。** 在 $ne\to\infty$ 时取
$K=\lfloor Le/(ne)^{1/4}\rfloor$。
有 $K=o(Le)$ 和 $L/(K\sqrt{n/e})\to0$，可按原稿 §4.4 的端点消去有偏项。无偏时仅比较 $b=0,1$，均值差已知，无需端点消偏。两种情况下 $v(I_X+I_E)\to (1-z_0)z_2^2+z_2(z_2-1)=z_2 A$。因此相应的 $\liminf nR/e$ 至少为 $\kappa A/z_2$，再取 $z_0\downarrow0,z_2\uparrow\infty,\kappa\uparrow1$ 即得 2。证毕。

这一推导保留已知 $p$、整数隐类别和不可主动挑选时钟的限制。$ne$ 有界非零时的可偏最优常数仍待推导，正文不宜作同一比例断言。

## 5. 有限算术核验

以下独立程序在 Python 3.11 标准库下执行。它枚举一个含五个包的符号池，三种类别的位移为 $(1/2,1,2)$。取给定总时钟使两个区间的进入率分别为 $1/2,3/4$，后者来自两倍宽度。已知非均匀基底项可取任意固定值，另一符号池补齐总质量。分别给出没有赢家、一个赢家、重复赢家和两个不同赢家的记录，逐排列直接求所有未赢编号的区间归属概率，再独立用剩余计数递推。共 2,565 项有理数概率相等。程序核查的是区间编号历史的精确概率，条件连续时刻的无记忆分解仍依赖 §2 的推导。

~~~python
from collections import defaultdict
from fractions import Fraction as F
from itertools import permutations, product
from math import comb, prod

z = (F(1, 2), F(1), F(2))
alpha = F(13, 20)
L = 5
gaps = ((F(1, 2), F(3, 8), F(1, 8)), (0, F(3, 4), F(1, 4)), (0, 0, 1))

def mass(i, label):
    return alpha * z[label] / (2*L) + (1-alpha) * (i+1) / (L*(L+1))

def binomial(n, k, r):
    return comb(n, k) * r**k * (1-r)**(n-k) if k <= n else 0

tests = 0
for counts in [(2, 2, 1), (1, 2, 2), (3, 2, 0)]:
    worlds = set(permutations([j for j in range(3) for _ in range(counts[j])]))
    for winners in [(), (0,), (0, 0), (1, 3)]:
        remaining = sorted(set(range(L)) - set(winners))
        direct = defaultdict(F)
        paths = set()
        for labels in worlds:
            trace = tuple(labels[i] for i in winners)
            paths.add(trace)
            weight = prod(mass(i, labels[i]) for i in winners) * F(1, len(worlds))
            for cells in product(range(3), repeat=len(remaining)):
                value = prod(gaps[labels[i]][cell] for i, cell in zip(remaining, cells))
                direct[trace, cells] += weight * value
        for trace in paths:
            missing = list(counts)
            seen = set()
            weight = F(1)
            for i, j in zip(winners, trace):
                if i not in seen:
                    weight *= F(missing[j], L-len(seen))
                    missing[j] -= 1
                    seen.add(i)
                weight *= mass(i, j)
            for cells in product(range(3), repeat=len(remaining)):
                a, b = cells.count(0), cells.count(1)
                r = len(remaining)
                p0 = binomial(missing[0], a, F(1, 2)) / comb(r, a)
                p1 = 0
                if p0:
                    p1 = binomial(missing[0]+missing[1]-a, b, F(3, 4)) / comb(r-a, b)
                assert weight * p0 * p1 == direct[trace, cells]
                tests += 1
print("exchangeable interval histories", tests)
~~~

## 6. 已有文献的覆盖范围

本轮针对联合接口重新检索。已有方法直接覆盖多个局部构件。

- Cohen 与 Kaplan 的 *What You Can Do with Coordinated Samples* §2 第 5 页已用共享随机种子的阈值抽样表达入选事件。若公开种子，落选可给未见坐标的上界。其单项非负估计和二阶矩竞争性问题与这里的赢家、赢家概率和全行噪声联合实验有不同的观测核与损失。[原文](https://arxiv.org/pdf/1206.5637v6#page=5)
- Reiß 与 Selk 的 *Efficient estimation of functionals in nonparametric boundary models* 第 8 页式 (2.4) 用观测到达次数减累积风险建立鞅。代入指数噪声即可推出本稿的落选单侧校正及其条件二阶矩。该公式应清楚归入已有构件。[原文](https://arxiv.org/pdf/1407.4229v3#page=8)
- Chai 与 Wang 的 *Sample Complexities of Estimating Gumbel–Max Watermark Proportions with and without Reduction to Pivotal Statistics* §1.1 第 4 页比较公开 Gumbel 全量记录和主元压缩的极小极大样本复杂度。估计目标为水印比例，NTP 分布是干扰未知量。本稿相反地以指定固定 $q$ 的线性泛函为目标，并要求准确赢家概率。不得把“首次证明公开全噪声的统计价值”作为贡献。[原文](https://arxiv.org/pdf/2607.00224v2#page=4)
- Fanucci 与 El Hassani 的 *Gumbel Substitution* §3 和第 7 页式 (7) 已比较共享 Gumbel 下两个策略的赢家，并给出失配和 TV 的联系。该规则可作辅助候选的控制变量基线。若使用与奖励有关的主动作噪声来替换独立辅助流，给定主日志后的无偏性必须重验。[原文](https://arxiv.org/pdf/2611.27375v1#page=7)

检索覆盖 shared-seed coordination、Gumbel-max 全观测、概率回传、单侧边界回归、独立指数竞赛和重放控制变量。结合[既有项目查重](../../../literature_notes/route_one_prior.md)，尚未定位同时给出整行原始时钟实验、固定表线性泛函、任意非均匀小原子参考和 $2\varepsilon-\varepsilon^2$ 匹配极小极大首项的现有定理。该结论局限于实际检索范围。最有价值的证明增量是对已公开时钟的**所有连续信息**建立匹配下界，并把赢家与未赢信息放在同一个局部距离中计算。
