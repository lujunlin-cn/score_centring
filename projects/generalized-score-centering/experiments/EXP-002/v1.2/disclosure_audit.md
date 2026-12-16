# 公共随机数与赢家概率联合观测的独立复核

2026-12-16 · EXP-002 v1.2 · GPT-6 Codex 数学交叉审查

**复核结论。** [joint_disclosure.md](joint_disclosure.md) 的两条主定理在所列观测机制、严格正概率和风险量词下通过本轮数学复核。$D<2$ 的指数风险需要固定 $M,p,\varepsilon$，常数依赖这三者。均匀代理的三条曲线需要 $D\ge2$，其中 $P$ 的指数项保留指数常数 1。整组、固定神经网络、有限精度时钟和墙钟效率的含义另列。末尾附一条针对固定分数表的完整单纯形结论。以下为独立推导，未用其他审查结论充当证明。

## 1. 量词及可见信息

每次调用的 $M$ 个时钟独立、$\mathrm{Exp}(1)$，各行与固定主日志独立，行为向量 $q$ 在任何时钟生成前已定。$Y=\arg\min E_i/q_i$。$P$ 给 $(Y,q_Y)$，$G$ 给 $(Y,E)$，$J$ 给 $(Y,E,q_Y)$。已知 $p_i>0$，允许 $q_i>0$ 且 $\mathrm{TV}(q,p)\le\varepsilon$。分数表任意有限维、各行范数至多 1。风险为 $\|\hat\mu-\sum q_i s_i\|^2$ 的期望，再对表和行为律取最坏。$\mathrm{ub}$ 限制逐参数条件无偏，允许偏差的风险自然不大于它。

所有隐藏符号与随机置换只用于生成先验，其每个实现都在调用之前固定。$J$ 中赢家的精确概率不可被舍入替代，$G$ 中整行时钟不可被只回传赢家自己的时钟替代。三者均未授予重选主回答、挑选噪声或任意点名权。固定日志下若只关心一个节点，恢复误差乘 $A_h^2\tau_h^2$。多节点无偏且辅助条件独立时可加和。下界若要直接移给模型族，须检查相应的表与行为变化能在同一模型中实现。

## 2. 两个下界工具及公共时钟

**部分符号揭示。** 目标写作 $c\sum_{j=1}^k\sigma_j$ 加常量。给定与符号独立的其他全部随机数，只公开由这些随机数决定的一个子集，记指示 $I_j$，$P(I_j=1)\le\pi\le1/2$。若实际资料能由此模拟，就可在这一更强试验中推下界。取独立公平符号，则 $I_j\sigma_j$ 两两正交，未揭示的符号条件均值为零。对无偏规则 $T$ 有
$$
E[(T-ET)I_j\sigma_j]=E[T\sigma_j]=c.
$$
投影到这组正交变量后减去目标自己的方差，风险至少 $c^2\sum_j(1/E I_j-1)\gtrsim kc^2/\pi$。若允许偏差，令符号在给定 $U\sim\mathrm{Unif}[0,1]$ 时独立取正的概率为 $U$。给定揭示 $r$ 个、其中 $l$ 个正号，$U$ 后验密度正比于 $u^l(1-u)^{r-l}$。积分得 $l$ 在 $0,\ldots,r$ 均匀，后验方差对 $l$ 的均值为 $1/[6(r+2)]$。未见符号和的条件均值对于 $U$ 的斜率为 $2(k-r)$。总方差与 Cauchy–Schwarz 得先验风险至少
$$
\frac{2c^2}3 E\frac{(k-r)^2}{r+2}\ge
\frac{2c^2}3\frac{(k-Er)^2}{Er+2}\gtrsim\frac{k^2c^2}{1+k\pi}.
$$

**$G$ 的任意正代理下界。** $M\ge8$ 时，从 $p_i\le2/M$ 中选 $2\lfloor M/4\rfloor$ 项配成 $k=\lfloor M/4\rfloor$ 对。其余 $M\ge2$ 取一对。$k\ge M/8$。令 $\delta=\min(\varepsilon/3,M/(1024n),1/8)$，以 $(1-2\delta)p+2\delta/M$ 为基点，每对加减 $\sigma_j\delta/M$，各项为正，TV 至多 $2\delta+k\delta/M$。相反分数按 $p$ 均值居中再除 2 后，$c=\delta/M$。用 $a_i,b_i$ 记单项最小和最大质量，$A=\sum a_i\ge1-\delta,B=\sum b_i\le1+\delta$。给定时钟，若 $E_i/b_i$ 已大于某个 $E_j/a_j$ 则 $i$ 必输，若 $E_i/a_i$ 小于全部 $E_j/b_j$ 则必胜。只需揭示没有确定输赢的动作所在对的符号。每个配对动作的歧义概率为
$$
\frac{b_i}{A+b_i-a_i}-\frac{a_i}{B-b_i+a_i}
\le \frac{2\delta}{M(1-\delta)}+\frac{2\delta a_i}{(1-\delta)^2}
\le22\delta/M,
$$
其中 $a_i\le7/M$ 覆盖所有小 $M$。每对最多 $44n\delta/M<1/2$。代入上式得到 $\delta/n$ 和 $\delta^2/(1+n\delta)$ 的常数倍下界。$\delta\asymp\min(\varepsilon,M/n)$，$M\ge2$，故两界分别等价于 $g=\min(\varepsilon/n,M/n^2)$ 和 $\min(\varepsilon^2,g)$。本推导中确定赢家后可以停止揭示符号，若还给 $q_Y$ 就不能这样做。

**$G$ 的上界。** 用同一行计算代理赢家 $X$，直接积分得到 $P(X=Y=i)=[\sum_j\max(p_j/p_i,q_j/q_i)]^{-1}\ge\min(p_i,q_i)/(1+\mathrm{TV})$。故不匹配概率至多 $2\mathrm{TV}/(1+\mathrm{TV})$。无偏规则 $\mu_p+s_Y-s_X$ 的方差至多 $8\varepsilon$，平均 $n$ 次即给 $\varepsilon/n$ 项，$\mu_p$ 给可偏 $4\varepsilon^2$。$M/n^2$ 的独立压缩论证见附记。

## 3. 联合资料及 $D<2$ 的退化区域

**条件分布。** 单行给定赢家 $i$ 和时间 $t=E_i/q_i$，变量替换 $E_j=q_jt+r_j$ 对 $j\ne i$，联合密度在 $t,r_j\ge0$ 上为
$$
q_i e^{-t}\prod_{j\ne i} e^{-r_j}.
$$
因此各行时间与赢家独立。总时间 $T$ 有密度 $t^{n-1}e^{-t}/(n-1)!$。未见坐标 $j$ 的最小比值 $U_j=\min_l E_{lj}/T_l$ 在给定行时间与赢家后相互独立，且 $U_j-q_j\sim\mathrm{Exp}(T)$。这个条件律只依赖 $T$。逆向采样先将 $T$ 按单位参数 Dirichlet 分成行时间，再按 $T_l/T$ 选中每个未见坐标达到最小比值的行。该行取 $T_lU_j$，其余行取 $T_lU_j$ 加独立单位速率指数变量。已见坐标用已知真值和赢家时刻恢复。可见简化试验没有遗失依赖于 $q$ 的信息。

令未见集合为 $F$，其分数算术均值为 $c_F$。以精确已见贡献加 $q(F)c_F+\sum_{i\in F} U_i(s_i-c_F)$ 恢复均值。公共的 $1/T$ 均值偏移完全抵消，条件方差为 $T^{-2}\sum_{i\in F}\|s_i-c_F\|^2$。$n\ge3$ 时 $E T^{-2}=1/[(n-1)(n-2)]$。$n=1,2$ 该负二阶矩发散，若未见至多一项则直接精算，其他情形可用 $G$ 的上界。

**$D\ge2$，任意正代理。** $D$ 为 $p$ 升序最小质量和仍不超过 $\varepsilon$ 的最大项数。前 $m=\lfloor n/2\rfloor\ge2$ 行取已见值 $q_i$，未见取 $v_i=\min(p_i,U_i)$。每项的期望绝对误差至多
$$
\min\{ |p_i-q_i|(1-q_i)^m,\ 1/(m-1)\}.
$$
若 $p_i\ge q_i$，第二界来自 $E T^{-1}$，反向则用 $q_i(1-q_i)^m\le1/(m+1)$。前 $D$ 项及所有 $q_i<p_i/2$ 的项合计至多 $3D+1$ 项，因为后一集合的 $p$ 总质量至多 $2\varepsilon$，无法分成两个各 $D+1$ 项的子集。余项 $q_i>\varepsilon/[2(D+1)]$，合计期望误差至多 $2\varepsilon e^{-m\varepsilon/[2(D+1)]}\le4(D+1)/m$。直接总和还给出 $2\varepsilon$。归一化后 TV 至多 $\|v-q\|_1$。用后半独立行作 $G$ 代理控制得 $O(\min(\varepsilon/n,D/n^2))$，$n\le3$ 可直接用 $p$。对下界，令 $k=\min(\lfloor D/2\rfloor,\lfloor(M-1)/2\rfloor)\ge D/4$，取最小 $2k$ 项组成动作对，分配 $(2\pm\sigma_j)\eta$，其中 $\eta=\min(\varepsilon/(16k),1/(256n))$。外部按其原有比例吸收余量。TV 至多原集合质量与 $4k\eta$ 的较大值。外部最快者时间 $T_0$ 的均值至多 $4/3$，故可能赢的对每行被揭示的概率至多 $6\eta E T_0\le8\eta$。实际联合资料可全部模拟。令 $c=\eta,\pi=8n\eta$，上一节得到 $k\eta/n$ 和 $(k\eta)^2/(1+kn\eta)$ 量级下界，对应式中 $D\ge2$ 两种风险。

**$D<2$，固定 $M\ge3,p,\varepsilon>0$。** 设 $L=p_{(1)}+p_{(2)}-\varepsilon>0$，$\beta=1-L$。各对在 $q$ 下质量至少为 $L$，同时未见的概率至多 $\beta^n$。利用
$$
\sum_{i\in F}\|s_i-c_F\|^2=\frac{1}{|F|}\sum_{i<j\in F}\|s_i-s_j\|^2
$$
并令空集贡献为零，得联合无偏风险至多 $2\binom{M}{2}\beta^n/[(n-1)(n-2)]$。下界独立选两张表，对最小两项设 $x_i=L p_i/(p_i+p_j)$，$x_j=L-x_i$，外部按比例增至总质量 $\beta$。取
$$
0<c<\tfrac12\min(x_i,x_j,p_i-x_i,p_j-x_j).
$$
对内分别加 $(c/n,-c/n)$ 与 $(-c/n,c/n)$，两表各自的总 TV 恰为 $\varepsilon$，外部完全相同。取两项分数为 $+1,-1$，其余零，再按 $p$ 居中除以 2。目标相差 $2c/n$。用相同时钟耦合，两张表的联合记录逐行完全相同的事件至少包括所有赢家都来自外部。具体要求每行外部最快者同时胜过取两项各自最大质量的对内竞赛，其概率为
$$
[\beta/(1+2c/n)]^n\ge e^{-2c}\beta^n .
$$
事件上可令算法随机数也相同，两个平方误差的平均至少 $c^2/n^2$。故两种风险同阶为 $\beta^n/n^2$，在 $P$ 下可用固定扰动 $\pm c$ 给出 $\beta^n$ 下界。$P$ 的先导 $n-1$ 行若剩至少两项未知，最终独立一行给无偏估计，风险至多 $\binom M2\beta^{n-1}$。

**常数不能外推。** 取 $M=3,p$ 均匀，$\varepsilon_n=e^{-n^2}$，$\beta_n\to1/3$。此时 $\mu_p$ 的可偏上界 $4\varepsilon_n^2$ 及 $G$ 可达的无偏上界 $8\varepsilon_n/n$ 都是 $o(\beta_n^n/n^2)$。故该段须保留固定参数限定。$D=2$ 时选择一对的扰动下界可使总质量依预算收缩至零，指数上界的正 $L$ 条件在此消失。$M=2$ 时一项赢家概率已经确定另一项，单次 $P,J$ 均精确。

## 4. 均匀代理下精确概率回复的指数项

固定 $M\ge4$ 偶数、$D=\lfloor M\varepsilon\rfloor\ge2$，令 $t=n/M$。

### 4.1 上界

对 $n\le M$ 用样本均值，有 $1/n$。对 $n>M$，动作 $i$ 被纳入的概率 $a_i=1-(1-q_i)^n$，一经纳入便能读取 $q_i$。估计 $\sum_{i\in S}q_i s_i/a_i$ 无偏。因 $(1-q_i-q_j)^n\le(1-q_i)^n(1-q_j)^n$，加权纳入指示的非对角协方差非正。以各 $\|s_i\|$ 为向量代入该半正定矩阵，得非对角最坏贡献至多对角和。风险故至多 $2n^{-2}\sum f(nq_i)$，$f(x)=x^2/(e^x-1)$。

当 $x\ge t\ge1$，$f(x)\le C t^2 e^{-t}$，因为 $x/t\le1+x-t$，多项式乘负指数有界。当 $x\le t/2$，$f$ 有界，$1-x/t\ge1/2$。当 $t/2<x<t$，用 $u|f'(u)|\le C$ 得 $|f(t)-f(x)|\le 2C(t-x)/t$。三者合并后
$$
\sum_i f(nq_i)\le C\left(Mt^2e^{-t}+\sum_i(1-Mq_i)_+\right)
\le C(Mt^2e^{-t}+2D).
$$
故上界为常数乘 $e^{-t}/M+D/n^2$，可偏规则可再取已知代理风险上界。

### 4.2 标签试验及超几何端点

取 $m=2\max(1,\lfloor D/8\rfloor)$，$H=M-m$。$D/8\le m\le D$，$H\ge M/2$ 且 $H,m$ 都为偶数。正负分数组各有 $M/2$ 个编号。以 $\theta\in\{0,1\}$ 标记两世界，在两组内分别随机选 $H/2+\theta h$ 和 $H/2-\theta h$ 个高项。$1\le h\le m/2$ 保证选数均合法，低项各质量 $\xi/m$，高项各质量 $(1-\xi)/H$，$0<\xi\le m/(2M)$。两目标之差
$$
\Delta=\frac{2h}{H}(1-M\xi/m)
$$
介于 $h/M$ 与 $4h/M$。各世界目标在排列后固定。若 $W=2\theta-1$ 等概率取正负，$d=E[E(W\mid\mathcal D)^2]$，先验风险至少 $(\Delta/2)^2(1-d)$。对无偏估计器，减去两世界目标中点得 $T$，$E[TW]=\Delta/2$。由 $E[T E(W\mid\mathcal D)]=\Delta/2$ 与 Cauchy–Schwarz，再减去 $\Delta^2/4$ 得 $(\Delta/2)^2(1-d)/d$。

概率至多 $n\xi$ 的事件“至少一个低项”可以赠送世界标签。全部高项时，先抽匿名高项位置，再给第一次出现的不同位置赋予均匀无放回的高项编号。给定已见不同位置数 $K$，抽样顺序中重复模式不依赖世界，正号数 $X$ 服从超几何。给定 $X$ 时，正号顺序及每种符号内的不同实际编号依次均匀，独立于 $\theta$。原因是每个符号池上任选同数目的已见编号，高项先验对任意编号置换不变。赢家精确概率均为 $(1-\xi)/H$。因此两世界的差异全部在 $X$ 的分布内。

设正号总数从 $l$ 变到 $l+1$，$H/2\le l\le H/2+h-1$。$H-l\ge H/4$ 成立，小端 $H=2,4$ 时 $h=1$。由无放回抽取的计数得到
$$
P(x)=\binom lx\binom{H-l}{K-x}/\binom HK,\qquad
Q(x)=\binom{l+1}x\binom{H-l-1}{K-x}/\binom HK .
$$
设 $A=(H-l)(l+1-x),B=(l+1)(H-l-K+x)$。由恒等式 $(l+1-x)\binom{l+1}x=(l+1)\binom lx$ 及负号侧对应式，$AQ=BP$，在仅一侧可取的端点也成立。可达并集上 $A+B\ge H(H-K+1)/4$ 且 $B-A=(H+1)x-(l+1)K$。于是
$$
\sum(\sqrt P-\sqrt Q)^2
\le\sum\frac{(P-Q)^2}{P+Q}
=\sum(P+Q)\frac{(B-A)^2}{(A+B)^2}
\le \frac{C K}{H(H-K+1)} .
$$
最后一步用 $E_P(B-A)=-(H-l)K/H$，$E_Q(B-A)=(l+1)K/H$，两侧方差至多 $(H+1)^2K(H-K)/[4(H-1)]$。这里 $K=0$ 时为零，$K=H$ 时最右侧为常数，允许支撑不重叠。跳 $h$ 个相邻参数后用欧氏范数三角不等式，平方界乘 $h^2$。

### 4.3 从未见数到统一指数

$Z=H-K$ 有 $u=EZ=H(1-1/H)^n$，令 $v=\min(n/H,1)$。两项未见的联合概率至多边缘概率相乘，因此 $\operatorname{Var}Z\le u$。$u\ge1$ 时小尾事件 $P(Z<u/2)\le4/u$，给 $E(1+Z)^{-1}\le6/u$，$u<1$ 用 1 即可。由 $d\le\sum(\sqrt P-\sqrt Q)^2$ 和 $K/H\le v$，有
$$
d\le n\xi+C h^2 v/(1+u).
$$
当 $h=1$，给定 $K\le H-1$ 时把不同位置增补到 $H-1$ 个。两世界在此增强试验中的 $X=H/2$ 概率分别为 $1/2$ 和 $(H/2+1)/H$。较少观测的重叠质量至少 $1/2$。由 $EZ^2\le u^2+u$ 与 $P(Z>0)\ge(EZ)^2/EZ^2$，得
$$
1-d\ge(1-\xi)^n u/[2(1+u)].
$$

令 $J_0=(1+u)/v$。若 $J_0\ge16\max(1,C)$，取 $h$ 为 $m/2$ 与 $\lfloor\sqrt{J_0/(16\max(1,C))}\rfloor$ 的较小者。$h\gtrsim\min(m,\sqrt{J_0})$ 且令 $\xi\downarrow0$ 后 $d$ 的上界为 $C h^2/J_0\le1/16$。代入偏与无偏下界，得 $R_P\gtrsim\min(m^2,J_0)/M^2$ 和 $R_P^{\rm ub}\gtrsim J_0/M^2$。若 $J_0$ 较小，用 $h=1$ 的重叠下界，因 $u$ 有统一上界且 $v$ 有统一正下界，两类风险都至少为常数乘 $u/(vM^2)$。可以对每个 $M,n$ 单独令 $\xi\downarrow0$，因每个正 $\xi$ 的先验风险都已下界于与估计器无关的量，无须假设估计器在零概率连续。

若 $n\le M$，则 $n/(H-1)\le4$，$u\asymp M$ 且 $v\asymp n/M$。若 $n>M$，$v=1$，且 $D/n^2\le\varepsilon/n\le\varepsilon^2$。联合观测的可偏下界已给此 $D/n^2$ 项。余下只需比较 $e^{-t}/M\ge D/n^2$ 的区间。由 $M\varepsilon<D+1\le2D$ 得
$$
t\varepsilon\le2t^3e^{-t}\le54e^{-3},\qquad
\frac{n}{H-1}-t=\frac{t(m+1)}{H-1}\le 6t\varepsilon .
$$
后式可由 $H-1\ge M/4$ 和 $m+1\le3D/2$ 得到。故
$$
u\ge H e^{-n/(H-1)}\ge \tfrac12 M e^{-t}e^{-324e^{-3}} .
$$
这里可以取不依赖 $M,n,\varepsilon$ 的常数，同时保留指数中的精确 $1/M$。对两段分别取下界，再用 $\max(x,y)\ge(x+y)/2$ 合并，即得定理 2。若直接在整个 $n>M$ 区间把 $H$ 替换为常数比例的 $M$，将无法保持该指数项。

## 5. 独立离散核对

为避免重复原稿的组合数实现，以下直接递推无放回正号数的分布，同时递推 $n$ 个有放回编号历史按不同位置数聚合的计数。按 $K$ 对两先验的三角判别量求期望，覆盖 $H=2,4,\ldots,30$、$1\le n\le3H+1$、$1\le h\le\max(1,\lfloor H/4\rfloor)$。Python 3.11 标准库运行结果为 3,591 组检查通过，$d(1+u)/(h^2v)$ 观测最大值约 1.333333333。该有限网格只核对公式，不用于确定普适常数。

~~~python
from fractions import Fraction as F
from functools import lru_cache

@lru_cache(None)
def signs(H, good, k):
    if k == 0:
        return (F(1),)
    ans = [F(0)] * (k + 1)
    for x, mass in enumerate(signs(H, good, k-1)):
        left = good - x
        total = H - k + 1
        ans[x] += mass * F(total-left, total)
        ans[x+1] += mass * F(left, total)
    assert min(ans) >= 0 and sum(ans) == 1
    return tuple(ans)

@lru_cache(None)
def sep(H, k, h):
    P = signs(H, H//2, k)
    Q = signs(H, H//2+h, k)
    return sum((a-b)**2/(a+b) for a,b in zip(P,Q) if a+b)/2

count = 0
largest = F(0)
for H in range(2, 31, 2):
    # Count histories of n ordered samples, grouped by distinct labels K.
    ways = [1] + [0]*H
    for n in range(1, 3*H+2):
        ways = [k*ways[k] + (H-k+1)*ways[k-1] if k else 0 for k in range(H+1)]
        assert sum(ways) == H**n
        u = H*F(H-1,H)**n
        v = min(F(n,H), 1)
        for h in range(1, max(1,H//4)+1):
            d = sum(F(t,H**n)*sep(H,k,h) for k,t in enumerate(ways) if t)
            if h == 1:
                assert 1-d >= u/(2*(1+u))
            assert 0 < d < 1
            largest = max(largest, d*(1+u)/(h*h*v))
            count += 1
print(count, round(float(largest), 9))
~~~

## 附记 A · 固定分数表、完整单纯形下的直径定理

**独立补充命题，待另一审查者复核。** 与上述定理的量词区别在于此处预先给定一张固定表，不再对分数表取最坏。$q$ 任取完整开单纯形中的点，$M\ge2$，$n\ge1$。仅可见公共时钟和赢家编号 $G$。令 $\mathcal D_s=\max_{i,j}\|s_i-s_j\|$，并以 $R_G(s)$ 表示固定该表后的风险，则
$$
R_G(s)\asymp R_G^{\rm ub}(s)
\asymp \mathcal D_s^2\min\{1/n,M/n^2\}.
$$
两个常数独立于表、向量维数和 $M,n$。若 $\mathcal D_s=0$，目标已知。若 $M=1$，所有风险为零。该结论不要求 TV 缩小，也不适用于附加真实行为模型、近似排序承诺或概率回复的实验。

### A.1 固定表上界

样本均值的风险是 $E\|s_Y-s_{Y'}\|^2/(2n)\le\mathcal D_s^2/(2n)$，其中 $Y'$ 为独立副本。以下另证 $M/n^2$ 上界。$n\ge2$，取 $m=\lfloor n/2\rfloor$ 条先导，令概率向量 $r$ 满足
$$
r_i\ge0,\quad\sum r_i=1,\quad
E_{t,Y_t} r_j\le E_{tj}r_{Y_t}\qquad(1\le t\le m,\ j\ne Y_t).
$$
在此闭凸多面体上取离均匀表欧氏距离最小的点 $\hat r$。$q$ 严格可行，解存在且唯一。$\hat r_i=0$ 时规定其比赛时间为无穷。投影映射可由枚举有限个活跃集合并求解相应仿射投影得到，故可测。

在 $m+1$ 行联合资料上，所有约束法向量投影到维数 $M-1$ 的和为零子空间。目标负梯度属于最优点活跃法向量生成的锥。否则可找对所有活跃法向量内积非正、同时使目标严格下降的方向，小步即矛盾。若正系数中有线性相关性，沿一条相关向量调整到至少一项为零而其余均非负，反复可留至多 $M-1$ 项。保留这些项及单纯形约束时，原解仍可行且满足一阶条件，故仍为唯一解。删去未涉及任何保留项的一行，拟合不变且预测满足该行。对于每一种留一，拟合与所删时钟独立，正质量动作之间平分的概率为零。因此所有留一误判合计至多 $M-1$，由交换性得新样本错误率期望至多 $(M-1)/(m+1)$。

在剩余 $n-m$ 条独立行上，用 $\hat r$ 的同一时钟赢家 $X$，取 $\sum_i\hat r_i s_i+s_Y-s_X$ 的平均。给定先导其期望为 $\mu(q)$。每行风险至多 $\mathcal D_s^2 P(X\ne Y\mid\hat r)$，故风险至多 $\mathcal D_s^2(M-1)/[(m+1)(n-m)]$。与前述普通样本均值按已知上界取优即可。此处拟合和积分可以需要遍历全部词表，结论只计回复次数。

### A.2 任意表下界

取实现直径的两项，以沿该弦的单位方向投影到标量。将一端置为 0、另一端置为 $\mathcal D_s$。所有其他投影 $f_i$ 均在该区间内，因为超出时到另一端的距离便超过直径。必要时调换方向，使至少 $\lfloor M/2\rfloor$ 项的投影不低于 $\mathcal D_s/2$。取其中 $k=\min(n,\lfloor M/2\rfloor)$ 个不同远项，端点 0 为锚点。

用严格正的未归一化权重构造先验。锚点权重 1，远项 $j$ 的权重 $(1+b_j)/(16n)$，$b_j$ 独立公平取 0 或 1。其余动作若存在，等分总量 $1/8$。所有权重一起归一化得到行为律。因总量至多 $5/4$，投影目标 $F(b)=\sum_iq_i f_i$ 至多 $\mathcal D_s/4$。其余比特任意固定时，翻转第 $j$ 个比特使目标上升
$$
F(1,b_{-j})-F(0,b_{-j})
=\frac{f_j-F(0,b_{-j})}{16n\sum_i \mathrm{weight}_i(1,b_{-j})}
\ge\frac{\mathcal D_s}{80n}.
$$

赢家对全部权重的共同缩放不变。给出所有时钟，若某一行有 $E_{tj}\le E_{t,\mathrm{anchor}}/(8n)$，就额外揭示 $b_j$。未揭示的动作在每行都输给锚点。故这一加强试验足以重建真实赢家和全部时钟。每个比特被揭示的概率至多 $n/(8n+1)\le1/8$，揭示集合独立于所有比特。给定该试验资料，未揭示比特仍独立公平。用相互正交的 $2b_j-1$ 投影目标，未揭示的每项都有
$$
E[(2b_j-1)F(b)\mid\mathrm{data}]\ \ge\ \mathcal D_s/(160n).
$$
条件方差至少为以上各系数平方之和。取期望，先验风险至少 $(7/8)k\,\mathcal D_s^2/(160n)^2$。$k\ge\min(n,M)/3$，而原向量的平方误差不小于投影误差，故下界成立。它对任意有偏规则也有效。

### A.3 两动作及接口边界

$M=2$ 时上式仍给 $G$ 的 $\Theta(\mathcal D_s^2/n^2)$ 风险。锚点以外仅一个隐藏比特，锚点权重 1，不再分配其他动作。若给出赢家概率，$P,J$ 在第一次回复后就可精确求得两项质量。上述未归一化构造随比特改变所有归一化概率，即使赢家为锚点，其精确概率也会泄露额外信息，所以该证明严格限于 $G$。

复核基于 joint_disclosure.md 原件 SHA-256 `e9293a4e0afc7bce31af6a8ae815b73343c69f5773a392e4106d3a458ab3d72e`。
