# 动态占位和双行字典对照的独立复核

2026-12-16 · EXP-002 v1.2 · GPT-6 Codex 数学交叉审查

**结论。** [limits_audit.md §5](limits_audit.md) 的反例成立。放开每个编号的固定保留状态，允许根据过去已公开的赢家和时钟剔除当前不可能获胜的编号时，原稿指定的一类大支持序列只用 $M$ 个消息状态就能逐表无偏并达到联合观测的极小极大首项。结论依赖重复访问同一个固定行为律、公开连续随机数、当前赢家的精确概率及逆权重。它限制“只发编号”的解释。真正只给原赢家和公共噪声的接口仍有单独下界。

[双行字典对照](../../../literature_notes/clock_prior.md)的码长、条件无偏、风险恒等式和校准排序留出计数通过复核。历史上界取决于主动作条件边缘律的假设。允许三个种子之间同时任意依赖时，较保守的块大小会改变数值。已知反向矩不能单凭这些上界判别固定网络上的名次。

## 1. $M$ 个状态的条件与构造

**量词。** 每行消息取自同一个大小为 $M$ 的字母表，某些历史下允许若干状态闲置。给定公开历史，接收方在每条可达路径都能解出本行的真实赢家。这个要求允许赋予某些可能的赢家多个当前状态，同时不给已被排除的编号预留状态。若要求每一个词表编号都在每一种公开历史下保留状态，最多 $M$ 个状态就只能是赢家编号的一个公开置换。两类问题涉及不同限制。

设 $0<x<1$ 是固定 TV 上限，通信只允许逐行利用 $(X,q_X)$、公共时钟、额外公共随机数和过去的公开回复。原稿的构造在 $n\to\infty,\ n\max_i p_i\to0,\ M\le n^{2-\delta}$、固定 $0<\delta<1$ 下成立。由 $\max_i p_i\ge1/M$ 自动得到 $n=o(M)$。例如取均匀表和 $M=\lceil n^{3/2}\rceil,\delta=1/3$。这些条件是该构造的充分条件。逐表无偏是给定未知参数、主日志后对全部辅助随机带的期望，强行固定全部辅助过去后会改变条件。

### 1.1 公共排除与量化资格

固定一条当前行 $E$，设 $v_j=E_j/\sum_l E_l$。对任一旧行 $E'$，把 $X'=\arg\min E'_j/q_j$ 与 $Y'=\arg\min E'_j/v_j$ 比较。若 $Y'\ne X'$，则
$$
q_{Y'}/q_{X'}\le E'_{Y'}/E'_{X'}<v_{Y'}/v_{X'} .
$$
因此 $E_{Y'}/q_{Y'}>E_{X'}/q_{X'}$，已排除的 $Y'$ 无法成为当前赢家。时钟连续下平分概率为零。该规则对所有与旧行赢家相容的 $q$ 一致。候选编号的排除只依赖公开资料，不需要知道任何未回传的旧行概率。

令 $m=\lfloor n^{1-\delta/8}\rfloor$，$D$ 是前 $m$ 条旧行排除编号的并集。为控制稀有赢家，必须逐个条件于 $X=i$。此时 $E_i=q_i T$，$E_j=q_jT+Z_j\ (j\ne i)$，$T,Z_j$ 独立标准指数。$S=\sum E_j$ 是形状 $M$ 的 Gamma。$S>3M/2$ 的概率指数小。除赢家外至少有 $M/2-1$ 个 $q_j\le2/M$。其中 $Z_j\ge5$ 的个数期望至少 $(M/2-1)e^{-5}$，以指数高概率不少于 $c_0 M$，可取 $c_0=e^{-5}/4$。对每个这样的 $j$ 有 $v_j-q_j\ge(10/3-2)/M>1/M$。给定当前行，旧行独立，$P(Y'=j,X'\ne j\mid E)\ge v_j-q_j$。逐次展开旧行，至多已有 $m=o(M)$ 项遭排除，所以每次增加新排除项的条件概率至少 $c_0/2$。有界增量的条件二项支配给出
$$
\sup_{q,i}P(|D|<c_0m/4\mid X=i)\le C e^{-cm}
$$
对充分大的 $n$ 成立。此处不需要排除集合在给定 $q$ 之后独立于当前赢家。

取 $\eta=n^{-1+\delta/4},k=\lceil n^{\delta/16}\rceil,K=\lfloor n^{\delta/64}\rfloor$。资格集合 $\mathcal A=\{j:N_j\ge k\}\cup\{j:E_j\le\eta\}$ 中两部分大小分别至多 $m/k$ 和随机支配于 $1+\operatorname{Bin}(M-1,1-e^{-\eta})$。关键比例为
$$
\frac{K+1}k=O(n^{-3\delta/64}),\qquad
\frac{M\eta K}{m}=O(n^{-39\delta/64}).
$$
故条件于任一赢家，$(K+1)|\mathcal A|+1>|D|$ 的概率比任意负幂更小。$q_i\ge n^{-1+\delta/5}$ 时 $m q_i\gtrsim n^{3\delta/40}$，其与 $k$ 的比至少按 $n^{\delta/80}$ 增长。$q_i<n^{-1+\delta/5}$ 时 $P(E_i>\eta\mid X=i)\le e^{-n^{\delta/20}}$。以 $\mathcal B$ 记实际赢家未获量化子码，故对所有固定 $A>0$ 有 $\sup_{q,i}P(\mathcal B\mid X=i)=o(n^{-A})$。

### 1.2 单备用状态的严格无偏修复

先保留 $M-|D|$ 个基本状态。只有容量满足含额外一个备用位的条件时才发放子码，每个入选编号耗费 $K+1$ 个额外状态。若 $D$ 非空，哪怕容量检查失败仍有至少一个空位。若 $D$ 为空，量化分配一定失败，恰好没有额外空位。这时另留的独立旧行 $(E^0,X_0)$ 提供 $Y=\arg\min E_j^0/v_j$。当 $Y\ne X_0$ 时，又可排除 $Y$，从而至少空出一个备用状态。$Y\in D$ 时沿用原有空位即可。接收端知道原资格、原容量和备用位规则。它能够区分成功的精细编码、失败时仅送赢家和失败后触发备用位。备用位隐含赢家 $X=X_0$ 和量化档 $J=R$，其中 $R$ 事先共享且独立均匀。状态数从未超过 $M$。

给定当前行且 $X=i$ 时，$q_i>v_i$ 几乎处处。$Y=i$ 蕴含 $X_0=i$，因此
$$
P(X_0=i,Y\ne i\mid E)=q_i-v_i.
$$
设 $\Delta=q_i-v_i,\ L=E_i/\Delta$，独立的 $W>0$ 取密度 $f(w)=1/[2\sqrt w(1+\sqrt w)^2]$。令 $U=\sqrt W$ 即知 $\int_0^\infty f(w)dw=\int_0^\infty(1+u)^{-2}du=1$。给定前 $m$ 行、第二批先导、当前行和当前抖动，仍对独立备用旧行、$R,W$ 积分。失败事件 $\mathcal B$ 在这些条件下已经确定。在失败时取随机乘子
$$
Z_0=\mathbf1_{\{X_0=i,Y\ne i,R=J,W<L\}}\frac{K+2}{E_i f(W)}.
$$
则
$$
E Z_0=\frac{\Delta}{K+2}\frac{K+2}{E_i}L=1.
$$
**备用旧行与第二批先导须独立，且失败判断不可读取这条备用旧行。** 跨正式行可共享备用旧行，但不能把更早正式行对它泄露的信息也放入上面的条件再断言乘子无偏。逐行期望及后面的 Jensen 界都不需要这个更强的断言。

### 1.3 小概率乘子与整体风险

令 $G=\sum_{j\ne i}Z_j$，则 $\Delta=q_iG/(T+G)$，$L=T(1+T/G)$。对失败补偿乘子，
$$
\begin{aligned}
E Z_0^2
&=\frac{(K+2)\Delta}{E_i^2}
\int_0^L 2\sqrt w(1+\sqrt w)^2dw\\
&=\frac{K+2}{q_i}\left[
\frac43 T^{-1/2}(1+T/G)^{1/2}
+2(1+T/G)+\frac45 T^{1/2}(1+T/G)^{3/2}
\right].
\end{aligned}
$$
方括号记为 $F$。$T$ 为标准指数，$G$ 为形状 $M-1$ 的 Gamma，二者在 $X=i$ 下独立。$E F^{3/2}$ 的负幂最多用到 $E T^{-3/4}$ 和 $E G^{-9/4}$，在 $M\ge4$ 时有一致上界。

设完整码字下的当行向量输出为 $Z$。条件于 $X=i$，落选激活数的各阶下降阶乘矩至多 $T$ 的同阶幂，且正部总和至多 $T$。$w,\rho$ 随 $K\to\infty$ 趋于 1，第二批先导缺码直接置零，不使用备用位，故每个固定阶矩一致有界，进而 $E[\|Z\|^{12}\mid X=i]\le C$。$k'=\lfloor\sqrt n\rfloor$ 个先导的理想均值与缺码均值，其均方差可用 Jensen 和 Cauchy–Schwarz 控制为超多项式小，无须假设各行缺码指示独立。给定先导，附加时间修正的均值系数为零，所以先导轻微偏差不改变最终的无偏性。

真实与完整码字的每行均方差至多
$$
 C(K+2)\sum_{i=1}^M \frac{q_i}{q_i}
  P(\mathcal B\mid X=i)^{1/6}.
$$
这里对 $\mathbf1_{\mathcal B},\|Z\|^2,F$ 分别用 $6,6,3/2$ 三个指数。这一步中 $q_i$ 必须逐项抵消，只有无条件失败概率上界不够。由于 $M(K+2)$ 为至多多项式，误差为 $o(n^{-A})$，任意 $A>0$ 均成立。即使所有正式行共享一条备用旧行，平均误差的均方差也由逐行差的平均上界控制。总计消耗 $m+1+k'=o(n)$ 行先导，正式 $n-m-1-k'$ 行均值仍达到 $x(2-x)/n+o(1/n)$ 的风险上界。完整 J 可模拟所有回复，给出相同下界。[完整 J](race_constant.md) · [先导风险核验](packet_review.md)

**适用边界。** 小预算可先使用普通赢家均值，最后一批行数须为正。渐近论证没有提供可用的有限预算阈值。该反例要求精确读取 $q_X$ 与连续共享带，线上逆权重可能很大。它解决发送状态个数能否降至 $M$ 的问题。固定宽整数仍需 $\lceil\log_2 M\rceil$ 位。动态剔除需对同一节点重放许多旧行，不宜直接用作单行 Qwen 测试方案。

## 2. 双行字典的费用与统计依据

### 2.1 字典、回退和风险

按每赢家 $m$ 个总状态，固定 $k$ 个字典编号时，容量为 $Mm+(km)^2$，已含单行和双行的区分，不需额外标志。双行时需恢复两个有序状态，分别配对对应时钟。未能同时命中字典时，用双方已知、独立于这两次调用的公平位选择回退行。条件于两次真实输出，回退时的期望为两者平均，条件方差为差值平方的四分之一。两条独立同分布、给定主记录无偏的估计分别为 $Z_1,Z_2$，每行风险为 $V$，双命中事件为 $S$，则
$$
R_{\rm dict}=\frac V2+\frac14 E[\mathbf1_{S^c}\|Z_1-Z_2\|^2]
=V-\frac14 E[\mathbf1_{S}\|Z_1-Z_2\|^2].
$$
因此 $V/2\le R_{\rm dict}\le V$，仅在对照使用同一单行量化规则时可比较。若回退按照较高获胜概率或较早获胜时间选择，这个条件均值论证通常失效。初始纯编号无序对方案可对所有含重无序编号对做循环平移。$M=151936$ 时纳入概率为 $2(2^{32}-M)/(M(M+1))=0.3720919357$，对应降幅 $0.1860459679$，条件是回传信息只需恢复无序分数和。

每访问一次实际需两条独立辅助行。若时钟重放的所有随机信息能按已有协议预共享，32 位每位置在旧 409,229 次访问上是 1,636,916 字节。$k=1364$ 的字典用 18 位编号预分发一次另需 3,069 字节，合计 1,639,985 字节。字典若按模型、种子或两端分别发送需按实际份数计。每侧一行完整重放需 62,176,617,344 个指数时钟，采样端每次发两个状态或回退一个都要先产生两行，总数为 124,353,234,688。接收端可只重放实际使用的一行或两行。若回退公平位、时钟、抖动的随机根也需逐包传送，需增加该费用。

### 2.2 校准材料和样本选择

复核基准为仓库原始 [逐件清单](../v1.1/runs/RUN-002/verification/archive/hashes.json)。逐个校验 288 个题组记录和对应的 288 个主轨迹文件。三个种子的校准与留出语义题号合计 288 个不同值。排序只看各种子合计 96 道校准题的 209,027 个有效动作。出现次数相同，按词表编号从小到大排列。再读 192 道留出题的 409,229 个有效动作，逐题核对判分和有效长度。$56^2\sum a_i^2=2,288,000$。校准材料早于留出生成的依据是[封存屏障](../v1.1/code/worker11.py#L414)及[时序复核](../v1.1/runs/RUN-002/verification/provenance/review.md)。

| 位数 | $m$ | $k$ | 留出未覆盖动作 | 未覆盖的整数权重 | 剩余消息数 |
|---|---:|---:|---:|---:|---:|
| 24 | 1 | 4,077 | 915 | 4,640 | 3,351 |
| 32 | 1 | 65,534 | 92 | 455 | 110,204 |
| 32 | 48 | 1,364 | 1,166 | 5,900 | 1,091,584 |
| 32 | 110 | 594 | 3,180 | 14,912 | 8,938,736 |

$m=48$ 的主动作未覆盖权重比为 $5900/2288000$。真实双行的命中概率来自每次访问的 $q_j(\mathcal H)^2$，而存在跨位置异质性。未保存全部概率行时，无法由表中比例直接求出真实双行命中率。旧资料可用于备选方案设计，新增验证仍需重新取题并冻结字典及选择规则。

### 2.3 超鞅与历史风险上界

给定完整校准信息，将所有候选限制在这一个校准排序的 $M$ 个前缀字典中。每个时间块 $l$ 同时可有 $L$ 个访问，令 $C_l$ 为未命中个数。给定历史后本块每条有效轨迹的下一动作具有相应行为律，且每条访问是否有效已由此前 EOS 等信息确定。记 $D_l=\sum_{j\in l}q_j(\mathcal H^c)$。离开轨迹的访问补零，故 $E[C_l\mid\mathcal F_{l-1}]=D_l$，$D_l$ 可预测。对固定 $\lambda>0$，由凸函数的弦线界，
$$
E[e^{-\lambda C_l/L}\mid\mathcal F_{l-1}]\le
1-(1-e^{-\lambda})D_l/L\le e^{-(1-e^{-\lambda})D_l/L}.
$$
故 $S_m=\exp(\sum_{l\le m}[(1-e^{-\lambda})D_l-\lambda C_l]/L)$ 为非负超鞅，$S_0=1$。使用最大长度补零时可在确定时点用 Markov 不等式。同时覆盖 100 个预设 $\lambda$ 与 $M$ 个字典时取并集界，得
$$
\sum_jd_j\le \frac{L\log(100M/0.05)+\lambda\sum_l C_l}{1-e^{-\lambda}}.
$$
未知终局奖励造成的 $a_i^2$ 不能直接拿去定义可预测超鞅。原稿使用 $56^2a_i^2\le49$ 乘上述结论，再用实测分母相除，逐路径有效。若之后考察其他校准排序、事后重设候选网格或改变条件信息，仍须对选择重新处理。当前 95% 保证限于指定随机模型与候选族。已发生的固定 PRNG 轨迹、两个随机流的独立性及离散抽样与理想概率行的差别都须在新实现中核实。

令 $d_j=q_j(\mathcal H^c)$。每次未能双编码的指示至多为两次未命中指示之和。一个指示只依赖对应赢家，另一个估计误差独立且均值为零，故
$$
E[\mathbf1_{S^c}\|Z_1-Z_2\|^2]/4
\le d_j(H_{\max}+V_{\max})/2 .
$$
这里 $H_{\max}$ 控制给定单个赢家后的单行 MSE，$V_{\max}$ 控制未条件化的单行 MSE。给定赢家及抖动比例，窗口内的条件均值误差为 $f_X s_X-E_q(f s)+g(\rho-r)\mu_p$。用 $\|s_i\|\le1$，先取均方根得 $2+g\sigma$，再加上落选和时间条件方差的 $g^2(\rho+v\nu)$ 上界，窗外为 4。$V_{\max}$ 由单位表界中 $t\le1$ 获得。[单行公式](clock_packet.md)

按原有 $m=48,R=4096,g=0.7378079135542791,\lambda=0.25$，重算单行上界 0.432654840、$V_{\max}=1.946142237,H_{\max}=5.086708731$。代入旧留出原始摘要，得到以下对采样依赖假设的敏感性。每一行均是单独指定的采样模型，整体若再自适应选择风险模型则不能共用一次置信保证。

| 可预测块大小 $L$ | $\sum d_j$ 上界 | $\bar d$ 上界 | 双行单位表界 |
|---|---:|---:|---:|
| 1，完全逐位置展开的条件律成立 | 1,406.118 | 0.030114 | 0.322219 |
| 8，允许同一题八条回答在该步任意相关 | 2,024.225 | 0.043351 | 0.368768 |
| 24，三个种子按题索引及时刻对齐，可共同相关 | 3,437.041 | 0.073608 | 0.475164 |

$L=8$ 需能够依次公开三个种子的各个时间块，且对既有公开资料，下一块内每个动作仍有正确的条件边缘律。例如各种子使用条件独立的随机带即可。若需覆盖同一个题序和步号下三个种子任意相关，且其后仍有相应条件边缘律，可按这个对齐方案采用 $L=24$。旧作业存在独立种子键，键不同本身不足以证明任意条件律。与原文 32 位单行 28,268 状态界 0.385444 相比，块大小改变两条上界的次序。这些数字没有提供实际全参数 MSE 的优劣证据。

## 3. 独立复核入口

以下均用 Python 3.11 标准库。第一段以联合赢家二重积分的分段形式求 $P(X_0=i,Y=j)$，对 $j\ne i$ 求和后与 $\Delta$ 对照。遍历三组四动作质量组合、三个状态数及三种阈值，共 8,640 条有理算术检查，含极不均匀时钟与并列的非赢家比值。输出为 5,184、2,592、864。该核对验证离散算例和积分系数。统一二阶矩界依赖 §1 的条件论证。

~~~python
from fractions import Fraction as F
from itertools import permutations

def pair_mass(q, v, i, j):
    a, b = q[j]/q[i], v[j]/v[i]
    if b <= a:
        return F(0)
    cuts = {q[k]*v[j]/(q[i]*v[k]) for k in range(len(q))}
    grid = [a]+sorted(u for u in cuts if a<u<b)+[b]
    totals = [sum(max(y/q[i],u*z/v[j]) for y,z in zip(q,v)) for u in grid]
    return sum((r-l)/(s*t) for l,r,s,t in zip(grid,grid[1:],totals,totals[1:]))

for V0 in ((1,3,7,11), (1,1,2,5), (1,1,1,10**6)):
    count = 0
    for v0 in sorted(set(permutations(V0))):
        v = [F(x,sum(v0)) for x in v0]
        for q0 in permutations((2,3,11,13)):
            q = [F(x,sum(q0)) for x in q0]
            t = [e/y for e,y in zip(v,q)]
            i = t.index(min(t))
            if t.count(t[i]) != 1:
                continue
            event = sum(pair_mass(q,v,i,j) for j in range(4) if j != i)
            assert event == q[i]-v[i] > 0
            for states in (3, 11, 110):
                for ratio in (F(1,9),F(1), F(25,4)):
                    # Pick a scale so E_i/(q_i-v_i)=ratio is a perfect square.
                    Ei = ratio*event
                    assert event/states * states/Ei * ratio == 1
                    root = [F(1,3),F(1),F(5,2)][(F(1,9),F(1), F(25,4)).index(ratio)]
                    integral = 4*(root**3/3 + root**4/2 + root**5/5)
                    second = states*event/Ei**2 * integral
                    assert second >= 1
                    count += 1
    print(V0, count)
~~~

第二段在本文件目录执行，逐个读取归档摘要和主轨迹，而后重算表格和风险上界。输出为原始双行资料的计数、归一化摘要及三种 $L$ 的结果。

~~~python
import hashlib
import json
import math
import tarfile
from collections import Counter
from pathlib import Path

here = Path.cwd()
archive = here.parent / "v1.1/runs/RUN-002/verification/archive"
manifest = (archive / "hashes.json").read_bytes()
assert hashlib.sha256(manifest).hexdigest() == "73fceb04e9d20c7759847962381cbe6f8d4792adb3506c0b86dc5bafbb347508"
lookup = {r["path"]: r["sha256"] for r in json.loads(manifest)["files"]}
M = 151936
counts = {"cal": Counter(), "hold": Counter()}
weighted, keyset = Counter(), set()
moments = []
for seed in (2026121401,2026121402,2026121403):
    rows, traces = [], {}
    with tarfile.open(archive / f"evidence_{seed}.tar.gz", mode="r|gz") as source:
        prefix = f"RUN-002/seeds/{seed}/diagnostics/"
        for f in source:
            if not f.name.startswith(prefix):
                continue
            name = f.name[len(prefix):]
            if not name.startswith(("hold/row_", "cal/row_", "traces/")):
                continue
            raw = source.extractfile(f).read()
            assert hashlib.sha256(raw).hexdigest() == lookup[f.name]
            rec = json.loads(raw)
            if name.startswith("traces/"):
                traces[rec["data"]["semantic_id"]] = rec
            else:
                rows.append((name.split("/")[0], rec["data"]))
    assert len(rows) == len(traces) == 96
    for split, row in rows:
        key = row["semantic_id"]
        assert key not in keyset
        keyset.add(key)
        assert traces[key]["sha256"] == row["trace_sha256"]
        seq = traces[key]["data"]["outcomes"]
        assert [item["reward"] for item in seq] == row["rewards"]
        good = sum(row["rewards"])
        for item, spec, size in zip(seq, row["trajectories"], row["lengths"], strict=True):
            ys = item["tokens"]
            assert len(ys) == size and min(ys) >= 0 and max(ys) < M
            counts[split].update(ys)
            if split == "hold":
                scale = (8*item["reward"]-good)**2
                for token in ys:
                    weighted[token] += scale
                tv_sum = size*spec["tv_qp"]
                upper = math.floor(tv_sum)+(tv_sum % 1)**2
                moments.append((scale*tv_sum,scale*upper))

ranking = sorted(range(M), key=lambda token: (-counts["cal"][token],token))
assert len(keyset)==288 and counts["cal"].total()==209027 and counts["hold"].total()==409229
mass = weighted.total()
assert mass==2288000
for b, m in [(24,1),(32,1),(32,48),(32,110)]:
    k = math.isqrt(2**b-M*m)//m
    assert M*m+(k*m)**2<=2**b<M*m+((k+1)*m)**2
    c = sum(counts["hold"][y] for y in ranking[k:])
    raw = sum(weighted[y] for y in ranking[k:])
    print(b,m,k,c,raw,2**b-M*m-(k*m)**2)
    if m==48:
        miss=c

t, t2 = [math.fsum(values)/mass for values in zip(*moments)]
g=.7378079135542791
A=math.log(4096)/4095
B=A*4096
w=math.exp(-A)-math.exp(-B)
v=1-A*B
h=math.log(4096)/46
rho=-math.expm1(-h)/h
nu=-math.expm1(-2*h)/(2*h)
sd=math.sqrt(nu-rho**2)
mean=1+w*(g**2*(rho+v*nu*t2+sd**2)-2*g*rho*(1-t))
worst=1+w*g**2*(rho+v*nu+sd**2)
cond=4+w*((2+g*sd)**2+g**2*(rho+v*nu)-4)
print(t,t2,mean,worst,cond)
for L in (1,8,24):
    total=(.25*miss+L*math.log(2000*M))/(-math.expm1(-.25))
    rate=49*total/mass
    print(L, total, rate, (mean+rate*(worst+cond))/2)
~~~

LF 文本 SHA-256 如下，审查时的分段摘要以指定起始标题为首，截止下一二级标题之前。

- [limits_audit.md §5](limits_audit.md) `ce7b6029049b82f5e4dce701d9dff38ede87a42568174a55e48f82583d11e9d3`
- [clock_prior.md](../../../literature_notes/clock_prior.md) `3e722db99dc1adf781aab54955b6426b92b5f9685bfd0724b460a5f4baf6439d`。
