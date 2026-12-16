# PR 与点名查询最优常数的独立数学复核

2026-12-16 · EXP-002 v1.2 · 同类模型交叉审查。对象为 [hybrid_theory.md](hybrid_theory.md) 的 §§1–5、8，含定理 8 所用的 §§6.1–6.4。审查角度是下界、离散构造和常数。论文首创性、执行门禁及模型训练收益另需证据。

**结论。** 复核版的定理 1–4、7、8 在所列模型与量词下成立。定理 3 初稿在固定尾部总质量时把不可行的双向质量差代入上界。作者已按下述条件改正并加入回归检查。§8 的单位和 §2.3 的相邻世界似然比方向也已核正。保留定理 8 的关键约束为有限个连续凸矩、固定正上限、逐节点相同成本、直接条件抽样、$D_B\to0$、最坏已知有界分数表。实际快照的每一个固定分数表只自动继承上界。

## 1. 实质修正与有限复核

### 1.1 头部已知时的可行范围

设 $\alpha=p(L)$、$Q=q(L)$，$m$ 为 $L$ 上减少的质量，$u$ 为增加的质量。必须同时有
$$
Q=\alpha-m+u,\quad
0\le m\le\min(\alpha,\varepsilon),\quad
0\le u\le\varepsilon,\quad 0\le Q\le1.
$$
初稿 $u_*=\min(\varepsilon,Q)$ 漏掉 $m\le\varepsilon$。例如 $\alpha=3/4,\varepsilon=1/5,Q=13/20$ 时，初稿取 $u_*=1/5,m_*=3/10$，超出许可半径。可令 $\alpha$ 质量的原始尾部按比例缩为 $Q$，头部按比例补足，实际 TV 只有 $1/10$，故这一 $Q$ 确实可能观察到。修正后在闭包中同时最大的点是
$$
 u_*=\min(\varepsilon,Q,\varepsilon+Q-\alpha),\qquad
 m_*=\alpha-Q+u_* .
$$
该例中 $u_*=1/10,m_*=1/5$。对固定 $\gamma$，弦线上界随 $m,u$ 同增的斜率非负，因为凸函数上段的极限斜率至少为下段弦斜率。对已经最小化 $\gamma$ 的表达式也能独立核对，
$$
\frac{d}{dm}\left[
\frac{Q-\alpha+m}{\lambda}+
\frac{m(\alpha-m)}{1-\lambda+\lambda m}\right]
=\frac{(1-\lambda)(1-\lambda+\lambda\alpha)}
{\lambda(1-\lambda+\lambda m)^2}>0,\qquad 0<\lambda<1.
$$
因此修正后的设计给出定理 3 的同一主表达式。上界中 $Q$ 可由付费点名的头部求出。对有限动作表该极端分配可能只在放宽的闭包内成立。下界通过大支持的内部逼近趋近它。

### 1.2 成本与方向

若 $V_\Pi(\lambda)=D_\Pi/(1+\lambda^2 D_\Pi)$，则它是按回复条数的二阶矩证书。给定预算成本比换元 $\theta=\lambda c_R/\bar c(\lambda)$ 后，按总成本的证书为 $\bar c(\lambda)V_\Pi(\lambda)$。例如 $c_R=c_E=4$ 时按成本的数值恰为按条数的四倍。§2.3 的超鞅是以 $P_t$ 取期望的 $dP_{t+1}/dP_t$ 二阶矩，所以条件 $\chi^2$ 取相同方向。

### 1.3 算术见证

独立于作者核验脚本，用下方标准库程序逐项运行。对 $1/12$ 网格的 1,133 个可行三元组，初稿有 220 组越界。修正后的闭包端点与全部 12,463 个固定比例的最大值核对通过。另核对 9,801 组 2 至 6 类概率，检查投影等号方向、二阶矩与成本换元。所有比较都用有理数。最后保留脚本，供复制复算。

## 2. 大支持渐近常数

### 2.1 固定配比

给定 $w=1-\lambda+\lambda z$ 和 $E_\Pi z=1$，
$$
 E_\Pi[(z-\gamma)^2/w]=(1-\gamma)^2+
 (1-\lambda+\lambda\gamma)^2 E_\Pi[(z-1)^2/w].
$$
这个恒等式由 $z-\gamma=(1-\gamma)w+(1-\lambda+\lambda\gamma)(z-1)$ 直接给出。最小值和最优 $\gamma$ 与原稿 (5)–(7) 一致。对三点极值分布，$D=e(a+b)/[(1-\lambda a)(1+\lambda b)]$。$a=1,\lambda=1$ 时单独采用 $\gamma=0$ 得 1。$b\to\infty$ 只在内部逼近最后取极限。特别是 $\lambda=0,b=\infty$ 时单位回复数乘最坏风险可发散，有限预算均方风险仍然有限。

### 2.2 分包和相邻信息

取 $M\asymp\sqrt{N/p_{\max}}$ 时，$N/M,Mp_{\max}$ 同时趋零。每包截断累计和只损失一个原子大小，故 $2MP_r=1+o(1)$ 对所有包一致成立。对内部三类正概率，包内真实密度比是 $z_j/(2MP_r)$，预先留的连续约束余量足以吸收这一误差。两池类数相反平移使行为律总和为 1，目标斜率由**包行为质量**决定。强制分数在 $p$ 下均值为零时，平移并缩放后的目标另有已知常量，斜率乘 $1+o(1)$。

给定算法随机数和任意可行历史，旧包中动作精确质量已经给出，未见的排列仅受各池各类剩余数量影响。PR 抽到新包所在池和类的概率是
$$
 h_{\sigma j}=(C_{\sigma j}-r_{\sigma j})z_j/(2M).
$$
新包编号条件均匀，包内编号条件律已知。相邻 $t$ 的概率差为 $\sigma d_jz_j/(2M)$，所以 $\sum(\Delta h)^2/h=(1+o(1))I_R/M^2$。EVAL 的新包类别概率为 $(C_{\sigma j}-r_{\sigma j})/(M-r_\sigma)$，同理得 $(1+o(1))I_E/M^2$。若已见包，信息增量为零。$T/M=O(N^{-1/4})$，每个计数减去至多 $O(N)$ 后仍为 $M\pi_j(1+o(1))$，误差对历史和 $t$ 一致。概率查询若能同时给出其他候选的排名，这一步不再保证。

给定各步的可预测上界 $u_j$，有 $E_t[L_j^2\mid\mathcal D_{j-1}]\le(1+u_j)L_{j-1}^2$。逐步除去这些因子得到非负超鞅。实际路径的 $\sum u_j$ 有确定性上界，故可以控制最终二阶矩。这个论证依赖次数或成本的逐路径硬约束。仅给定期望次数时，预算随机量的指数矩无法由其均值保证。

### 2.3 允许偏差与自适应的必要常数

对混合世界中任意候选，平均偏差和方差均由最坏均方根误差 $r_N$ 控制。相邻均值差至多 $r_N \sqrt{\chi^2(P_{t+1},P_t)}$，沿整数链相加时只剩两个端点偏差。$M/(T\sqrt N)\to0$ 保证这两项不改变一阶常数。整数向量 $d$ 的逼近顺序需取固定方向，再让预算趋无穷，之后才让有理方向和内部参数分别逼近边界。

给定单位成本的最优实方向 $d_j=\pi_j(z_j-\gamma)/w(z_j)$，$\sum d_j=0$，$A=I_\lambda=V$。对 $\bar c(\lambda)V(\lambda)$ 求导可直接化成
$$
\frac{d}{d\lambda}[\bar c V]=c_R I_E-c_E I_R.
$$
故内部极小点使单位成本信息相等，两个端点则分别让唯一采取的请求类型达到最大单位信息。任一自适应路径不能超过 $B\max(I_R/c_R,I_E/c_E)$。由此 (3) 的常数与固定配比上界一致。仅混合重要性抽样的最优参数不能替代这一步对任意选点的下界。

## 3. 有限预算、重头部和缩小半径

- **同价先导。** 原稿 (10) 的 $\widehat t$ 为 $q$ 下 $[0,1]$ 变量的均值，方差至多 $t/r$。$S$ 为偶数使 $\lambda\ge1/2$。$\widehat t<1/2$ 时 $0\le\widehat t-x\le2/S$ 且 $\widehat t-x\le\widehat t$，故 $8(\widehat t-x)^2\le16\widehat t/S$。$\widehat t\ge1/2$ 时全用 PR，超额至多 $4(\widehat t-t)^2$。实际 $t=0$ 时 $\gamma=1$，每次残差为零。结论以先导和正式样本独立为条件。
- **重头部下界。** $L$ 上用 $\ell,\alpha,U$ 三个比值做包，头部固定为比例尾余量，$E z=Q_0$ 可异于 1，因为切向量约束仅要求 $\sum d_j=0$。内部 $m,u$ 留严格余量，真实 TV 在分包误差和有理逼近误差趋零时为 $(m+u+|m-u|)/2=\max(m,u)$。当比例趋于零，$U$ 项按 $u/(\lambda+1/U)$ 发散。比例趋于 1，低端项强迫 $\gamma\to0$，中间质量和增量的极限至少 $\alpha-m+u$。闭边界用联合下半连续和固定内点比例的连续性夹逼，定理 3 的极限交换合法。
- **双边小半径。** $v=\alpha/(8JL)$ 时，$2JL$ 个包最多耗质量 $\alpha/2$。任意 PR 先按固定对质量选一对，只用一次活跃性探针。符号是否首次出现前，给定其他块和随机数的失败分支确定一个 $c$。均匀秩 $U$ 满足 $E\min(U,c)=c-c(c-1)/(2L)\ge c/2$。故最多揭示 $2N/L$ 个符号的期望，平均概率至多 $1/4$。未见符号的条件独立性给可偏下界，已见符号均值正交给无偏下界。$J L\asymp\max(N,L)$ 将二者分别化为 (13)。
- **纯 TV 的有限保证。** $r=(p+\mathrm{Uniform}_M)/2$ 使 $k r_i\ge k p_i/2$ 且 $k r_i\ge k/(2M)$。正差项还可用 $nq_i$，因此得到 (14) 的两个正差界及负差界。当 $n=0$，$\gamma=1$，只用点名即可。$k=0$ 取全 PR。原均匀代理下界 [access_review.md](access_review.md) 需要 $d\ge128\max(n,k,1/\varepsilon)$ 及其相同历史下的截停论证，非均匀的充分条件单独列在原稿 §5.1。

## 4. 任意有限个凸矩约束

### 4.1 数据适应性与成本口径

先导概率比来自 $(1+z)\Pi/2$，所以原稿 §8.1 的 $Y_z$ 期望为 $A_\Pi$。在 $\eta\le\theta\le1-\eta$ 内，分母中的 $D=\theta z/c_R+(1-\theta)/c_E$ 满足 $D\ge\eta(1+z)/c_{\max}$。另有 $|z/c_R-1/c_E|\le D/\eta$。这分别给 $Y_z\le2c_{\max}/\eta$、$|\partial_\theta Y_z|\le2c_{\max}/\eta^2$ 和 $|\partial_\gamma Y_z|\le4c_{\max}/\eta$。取两个等距或准等距网格，总点数 $O(\eta^{-6})$，与设定一致。$\eta=B^{-1/6}$、$r=\lceil B^{2/3}\rceil$ 令最大经验误差为 $O(B^{-1/6}\sqrt{\log B})$。实际取整分母损失不超过 $c_{\max}/(B'\eta)$。这里的保证是加性，无法保证相对误差随 $C(\Pi)$ 的衰减同步消失。

### 4.2 单节点与增长节点数的下界

有限支持母律的每一点正且有限。先收缩 $z\mapsto1+\rho(z-1)$，$0<\rho<1$，再用正有理权重逼近并调整一个正值以保持均值 1。凸矩上限为严格正数，故 $E f_j(1+\rho(z-1))\le \rho\, E f_j(z)<c_j$，校正仍可保持全部约束。无需矩在零点或无穷远连续。固定这个母律后，各密度比均离开 0 与无穷，故成本目标在比例、控制变量上统一连续，(9) 的投影直接适用。先让预算趋无穷，再取逼近上确界的有限支撑序列，即使上确界只在支撑逐渐扩张时达到也不需交换两个极限。

对多个节点，$\delta=D_B^{1/4}$ 下删去 $K_h p_{hi}>\delta$ 的加权质量至多 $\delta^3$，删去坏节点的总权重至多 $\delta^2$。分包后每个保留比值的误差为 $O(\delta^{1/4})$。删去的动作取比值 1。因内部有统一余量，每节点的任意一种类别排列和整数扰动都满足全部约束，进而满足仅对全体取平均的放宽模型。上界的联合表在逐节点约束下也满足加权平均约束。

重查增长节点下界的三个技术点。

1. 先验内的离散正态有 $s_h\gtrsim \delta^{-5/8}\to\infty$。到边界的标准差数至少按 $\delta^{-1/16}$ 增长。$\operatorname{Var}(G\mid\theta)=O(\delta^{1/4}/B)$，利用 $r_h^2/(1+B r_h)\le r_h/B$，容许 $H$ 远大于 $B$。
2. 给定自适应历史，后验按节点分解。单个节点上每次新包概率为整数扰动的正仿射函数，故后验的非正态因子离散对数凹。平移单调性、矩母函数和三阶矩界给出后验均值斜率至多 $1+O(1/s_h)$。即使同一节点被集中访问，达到 $T_h$ 次后额外揭示的 Fisher 信息最多 $(1+o(1))/\sigma_h^2$，按已消耗的 $T_h$ 次计费仅为 $O(\delta^{1/4})$ 每次。
3. 共同实参数先验的信息 $\pi^2/u_B^2=o(B)$，条件信息增量的交叉矩为零。针对 $g(\theta)$ 的积分分部下界转移到真实随机目标 $G$ 时，必须用 $L^2$ 三角不等式，确保只损失 $o(1/\sqrt B)$，从而保持一阶常数。用两倍平方和界会损失常数。

此处“任意矩”限于定理 8 写出的有限个正上限、连续凸函数与固定允许区间。零半径、强制等号、非凸矩、随预算变化的上限及跨节点参数共享会改变内部逼近的可行性。KL、反向 KL、TV 和卡方约束按各自母律定义符合原假设。

### 4.3 端点与舍入

成本优化用的是 $\theta$。在 $\theta=1$ 取 $\gamma=1/S$，包络导数为 $-(1-1/S)/c_R+(E z^{-2}/S^2-1)/c_E$。在 $\theta=0$ 取 $\gamma=1$，导数为 $E(z-1)^2/c_E-E[z(z-1)^2]/c_R$。凸性给出两条端点判据。即使恰等于零，单端点最优也可以与其他最优配比并存。对舍入，真实设计分布和 $p$ 固定，误差界由 $w(\tilde z)\ge(1-\xi)w(z)$ 及 $E[z/w(z)]\le1$ 得出。若同时重算主采样律，需要额外控制目标变化。

## 5. 复核记录

复核时以 UTF-8 读入，换行统一为 LF。下面的摘要绑定已审查的版本。后续独立增补应另核新增部分。

| 文件 | SHA-256 |
| --- | --- |
| [hybrid_theory.md](hybrid_theory.md) | e8daa7db7d48b3ddce06161d05278c6612641666f3109b9afc6cb824ad7e6cce |
| [hybrid_verify.py](hybrid_verify.py) | bda7da815532f93e05d05aa2e6978f6095cc61b4c208ef7315be003c2ed06700 |
| [hybrid_verify.json](hybrid_verify.json) | e2599c00b4e2d2db760f390bdaad4b3150fa90c9997c7431f24fc1926a098894 |

作者脚本重跑通过，含 1,300 个包分配的自适应记录，$\chi^2=73/160\le53/100$，以及 293 个修正后的尾部质量可行性检查。复跑命令为

~~~powershell
py -3.11 -B projects/generalized-score-centering/experiments/EXP-002/v1.2/hybrid_verify.py --check projects/generalized-score-centering/experiments/EXP-002/v1.2/hybrid_verify.json
~~~

独立复核采用 Python 3.11 标准库。预期输出两行分别为 `1133 220 12463` 与 `9801`。

~~~python
from fractions import Fraction as F
from itertools import product

# All m,u pairs on a 1/12 grid with alpha,eps in (0,1).
g = [F(i,12) for i in range(13)]
valid = orig_bad = gridchecks = 0
for alpha, eps, Q in product(g[1:-1], g[1:-1], g):
    allowed = [(m,Q-alpha+m) for m in g if 0 <= m <= min(alpha, eps) and 0 <= Q-alpha+m <= eps]
    if not allowed:
        continue
    valid += 1
    old_u = min(eps,Q)
    old_m = alpha-Q+old_u
    if old_m > eps:
        orig_bad += 1
    candidate_u = min(eps,Q,eps+Q-alpha)
    candidate_m = alpha-Q+candidate_u
    assert (candidate_m,candidate_u) == max(allowed)
    for share in g[1:-1]:
        def cap(m,u):
            return u/share + m*(alpha-m)/(1-share+share*m)
        assert cap(candidate_m,candidate_u) == max(cap(*pair) for pair in allowed)
        gridchecks += 1
print(valid, orig_bad, gridchecks)

# The cost-weighted certificate and one-sided optimality for >3 ratios.
count = 0
for m in (2,3,4,5,6):
    p = [F(i+2, m*(m+3)//2) for i in range(m)]
    for vals in product((1,2,5),repeat=m):
        q = [F(v,sum(vals)) for v in vals]
        z = [q[i]/p[i] for i in range(m)]
        for cr,ce in ((2,1),(1,7),(4,4)):
            for l in (F(0), F(2,5), F(1)):
                w = [1-l+l*v for v in z]
                cost = l*cr+(1-l)*ce
                t = l*cr/cost
                gamma = sum(y/d for y,d in zip(q,w))/sum(y/d for y,d in zip(p,w))
                tilt = [y*(v-gamma)/d for y,v,d in zip(p,z,w)]
                assert sum(tilt)==0
                A = sum(x*v for x,v in zip(tilt,z))
                IE = sum(x*x/y for x,y in zip(tilt,p))
                IR = sum(x*x*v/y for x,y,v in zip(tilt,p,z))
                D = sum(y*(v-1)**2/d for y,v,d in zip(p,z,w))
                cert = sum(y*(v-gamma)**2/(t*v/cr+(1-t)/ce) for v,y in zip(z,p))
                assert cert == cost*D/(1+l*l*D) == cost*A == cost*(l*IR+(1-l)*IE)
                count += 1
print(count)
~~~
