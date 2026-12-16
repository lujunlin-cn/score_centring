# 有限码字估计器与多行补偿的独立审查

2026-12-16 · EXP-002 v1.2 · GPT-6 Codex 数学和工程复核

**结论。** [固定码字方案](clock_packet.md)的定理一、定理二在声明的连续时钟、独立抖动、固定主日志及受限编码权限下成立。多行先导补偿能恢复大支持极小极大首项，但短预算可增加风险。以下给出独立的有限样本风险等式、同一 TV 和 MC 方差却结果相反的例子，以及一个使用全部行的无偏交叉核对。实测建议优先使用单行和同载荷强基线，另记录真实用时。额外的全行交叉公式仅作证明复核和设计备选。

## 1. 单行无偏及方差

记 $W$ 为窗口事件，$w=P(W)$。给定 $X=i$，写 $E_i=Tq_i$，其余 $E_j=Tq_j+F_j$，联合密度按变量变换为
$$
q_i e^{-T}\prod_{j\ne i}e^{-F_j},\qquad T,F_j>0.
$$
因此 $T,X$ 独立，给定 $T,X$ 后其余 $F_j$ 是独立标准指数。$Ae^{-A}=Be^{-B}$ 给出 $E(T\mid W)=1,\operatorname{Var}(T\mid W)=v=1-AB$。解码值 $C=rT$，给定整行时钟，$r=e^{-hU'}$ 的 $U'$ 仍在 $[0,1)$ 均匀，因为将新的均匀抖动加上常数再取小数部分保持均匀。此结论需要对抖动平均，不能先固定抖动再使用它。

给定 $W,T,X,r$，取 $x_i=T(rp_i-q_i)_+$。赢家补偿恒为 $x_X$，落选者为 $\mathbf1_{F_i<x_i}(1+x_i-F_i)$。分别积分一次和二次幂得到 $x_i$、$x_i^2+1-e^{-x_i}$。定义 $f_i=1-\gamma\min(1,rp_i/q_i)$，$D(r)=\sum_i(rp_i-q_i)_+s_i$。令 $M(r)=\sum_iq_i f_i s_i=\mu_q-\gamma r\mu_p+\gamma D(r)$。在窗内将误差写成四个正交增量

$$
Z-\mu_q=
-\gamma(L_s-TD(r))+
(f_Xs_X-M(r))+
\gamma(1-T)D(r)+
\gamma(\rho-r)\mu_p .
$$

从左至右，每项对决定其右边所有项的变量取条件期望都为零。最后一项的均值为零。各项迹方差相加即为原文式 (2)，其中落选项含 $1-q_i$ 是因为它只在 $X\ne i$ 时有条件方差。窗外单独为无偏 $s_X$，两分支均值相同，故以 $w,1-w$ 加权即可。$d_i(r)=(rp_i-q_i)_+\le r(p_i-q_i)_+$。由 $\min(1,x)^2\le\min(1,x)$、$1-e^{-x}\le x$，前两项总方差至多 $1-(2\gamma-\gamma^2)\rho+2\gamma E_r\sum_i d_i(r)$。使用 $E_r\sum d_i(r)\le\rho t$ 与 $E_r\|D(r)\|^2\le\rho_2 t^2$，正好得到修订版式 (3)。

**独立零差检查。** 若 $p=q$ 且 $\mu_p=0$，则 $L_s=0$、$f_X=1-\gamma r$。全行风险恰为
$$
[(1-w)+w(1-2\gamma\rho+\gamma^2\rho_2)]V_q.
$$
只要 $V_q>0$ 且 $R,K$ 有限，$\gamma=1$ 仍有噪声。测试此处应核查上述非零量，只有两侧均使用同一精确概率整行时，精确中心参考的复制误差才应在数值容限内。

## 2. 多行定理的独立核对

### 2.1 有限样本精确恒等式

为避免将时间窗端点 $B$ 和估计向量混淆，令
$$
H=\mathbf1_W(C/\rho-1),\quad
Q=\mathbf1_W L_s/w,\quad
b_0=EQ=E_rD(r),\quad
m_2=EH^2=w[(1+v)\rho_2/\rho^2-1].
$$
$H,Q$ 窗外都置零。有 $EH=0$。记 $V_Q=E\|Q-b_0\|^2$，$R(c)=E\|Z+\gamma Hc-\mu_q\|^2$。若先导向量 $\hat b=k^{-1}\sum_{i\le k}Q_i$，后续 $n-k$ 行独立于先导，且 $1\le k<n$，则
$$
\boxed{ R_{\rm split}=\frac{R(b_0)+\gamma^2 m_2 V_Q/k}{n-k}. }\tag{A}
$$
给定先导，所有新行均值为 $\mu_q$，公共先导不会额外引入跨行协方差。展开 $R(\hat b)$ 并对先导平均，交叉项因 $E\hat b=b_0$ 消失，即得 (A)。若省略先导行的预算、仅给后 $n-k$ 行计费，会高估有限预算性能。$\operatorname{Var}Q$ 的迹至多 $(2t^2+t)/w$，界中允许 $Q$ 在窗口外为零。$n=1$ 不存在该拆分，只能用单行式。

把上一节后两个增量替换为
$$
\gamma(1-T)(D(r)-r c/\rho)+\gamma(\rho-r)(\mu_p-c/\rho)
$$
仍然正交。$D$ 的 Lipschitz 常数至多 1，故 $E_r\|D(r)-b_0\|^2\le\sigma_r^2$。在 $c=b_0$ 时，上式的两项总方差为 $O(\gamma^2\sigma_r^2)$，对于所有单位有界表一致。式 (A) 同时核对了原证明中先导误差系数、窗内条件方差与无条件方差之间的 $w$ 因子。

### 2.2 一个不浪费先导行的独立达到证明

取 $n\ge2$，$\gamma$ 事先固定，定义
$$
\bar Z_{\rm cross}=\frac1n\sum_i Z_i+
\frac{\gamma}{n(n-1)}\sum_{i\ne j}H_iQ_j .
$$
每个交叉乘积均值为零。后项分子可用 $(\sum_iH_i)(\sum_j Q_j)-\sum_iH_iQ_i$ 计算，避免二次循环。若把对角也并入并用 $n^2$ 作分母，偏差为 $\gamma E[HQ]/n$，一般非零。对角扣除关系须进入核验。

将 $\bar Z_{\rm cross}$ 拆为 $n$ 个 $Z_i+\gamma H_i b_0$ 的均值和退化余项 $\gamma\sum_{i\ne j}H_i(Q_j-b_0)/[n(n-1)]$。两者正交，因为各项积中至少一个独立指标只出现一次，其因子期望为零。余项的二阶矩只有同向和反向的有序对贡献，因此
$$
\boxed{ R_{\rm cross}=
\frac{R(b_0)}{n}+
\frac{\gamma^2[m_2 V_Q+\|E(HQ)\|^2]}{n(n-1)}. }\tag{B}
$$
这里 $H,Q$ 同行可以相关。独立性只要求不同行之间成立。由 Cauchy–Schwarz，$\|E(HQ)\|^2\le m_2V_Q$。故 (B) 既逐参数无偏又满足
$$
R_{\rm cross}\le \frac{R(b_0)}n+\frac{2\gamma^2 m_2 V_Q}{n(n-1)}
\le R_{\rm split}
$$
对所有 $1\le k<n$ 成立，最后一步使用 $k(n-k)\le n^2/4\le n(n-1)/2$。两个方案使用同样的码字，比较仅限新行都来自同一节点、$\gamma$ 相同、各次调用计费一致的条件。交叉版仍可能差于直接平均全部 $Z_i$，下文给出例子。

### 2.3 极小极大极限

取 $R=K+1$，有 $h=A=\log(K+1)/K$，$1-w\le h+1/(K+1)$，$1-\rho\le h/2$，$\sigma_r^2\le h^2/4$。故 $m_2,V_Q$ 关于表一致有界。令 $\gamma=1-\varepsilon$，$0<\varepsilon<1$ 固定，代入式 (A) 或 (B)，
$$
nR_{\rm split}\le 2\varepsilon-\varepsilon^2+
 O(h+1/k+k/n),\qquad
nR_{\rm cross}\le 2\varepsilon-\varepsilon^2+O(h+1/n).
$$
第一界要求 $k/n\to0,k\to\infty$，原文 $\lfloor\sqrt n\rfloor$ 可行。$K\to\infty$ 即 $b-\log_2 M\to\infty$ 足够。若 $\varepsilon$ 未知，额外独立先导对 $\gamma$ 作估计，窗口内正差质量与 TV 的偏差至多 $1-\rho$，先导均值方差至多 $1/(kw)$。取截断 $\hat t\in[0,1]$ 后，$\gamma=1-\hat t$ 使上界主二次式相对 $t(2-t)$ 只多 $(\hat t-t)^2$。这些训练前估计成本也应计入。

**反向下界复核。** 每个受限码字都可由 $(X,E,q_X)$ 和额外独立 $U$ 模拟，故完整资料的下界也约束压缩方案。为核对下界常数，独立重建 [race_constant.md §3–4](race_constant.md) 的关键步骤。设 $n\max p_i\to0$，以近等 $p$ 质量划成 $2L$ 个包，$n/L\to0,L\max p_i\to0$。在正负两池，各类计数为 $L\pi_j\pm u d_j$、类别相对质量 $z_0<1,z_1=1,z_2>1$。包质量为 $z_j/(2L)$，包内按原 $p$ 比例。两个池的各类总数固定，因而所有 $q$ 归一，标量均值为 $uA_0/L$，$A_0=\sum z_jd_j$。

- 先读所有赢家。每个新类回复概率为该池剩余类数乘 $z_j/(2L)$。相邻整数 $u,u+1$ 的平方 Hellinger 距离按 $\sum(\sqrt P-\sqrt Q)^2$ 定义，$n$ 次至多 $(1+o(1))nI_X/(4L^2)$，$I_X=\sum z_j d_j^2/\pi_j$。已见包的重复没有新增类别信息。
- 再读未赢时钟。总时长 $S$ 与赢家独立，未赢包的等价观测乘 $2L$ 后为 $z_j+\operatorname{Exp}(S/(2L))$。依次过相邻类别区间，未到达且具备资格的数目由原累计类数减累计已赢及此前已到达的包数给定。剩余未见编号因均匀置换而交换对称，条件于到达数，编号和区间内到达时刻不带额外参数信息。先截停 $S>n+n^{3/4}$ 或某个到达数大于固定充分大倍数 $n$ 的情形，截停概率 $o(1/n)$。将估计投影至 $[-1,1]$ 后截停代价同阶，不能把这个代价与未截断日志的 Hellinger 界直接相加。
- 区间计数为二项分布。若其总试次数为 $N$，相邻差固定整数 $d$，概率 $a=o(1)$，则距离平方至多 $(1+o(1))d^2a/(4N)$。在 $N+1$ 次的律下，$N$ 次的似然比 $Z=(N+1-X)/[(N+1)(1-a)]$，$E(1-Z)^2=a/[(N+1)(1-a)]$。由独立 Bernoulli 中心和的四阶矩，$E(1-Z)^4\le3(E(1-Z)^2)^2+E(1-Z)^2/[(N+1)^2(1-a)^2]$。展开 $(1+\sqrt Z)^{-2}$ 在 1 附近的常数并用全域误差界 $2|Z-1|$，得单步系数 $1/4$。按距离三角不等式求 $|d|$ 步。两池合计新增 $(1+o(1))n I_L/(4L^2)$，其中 $I_L=\sum_{j<2}(z_{j+1}-z_j)(\sum_{\ell\le j}d_\ell)^2/(\sum_{\ell\le j}\pi_\ell)$。
- 令 $r_*$ 为最坏均方根。相邻两世界期望差 $\Delta$ 满足 $\Delta^2\le H^2(4r_*^2+\Delta^2)$，由在两均值中点展开密度平方根之和与差得出。取 $|u|\le\lfloor Ln^{-1/4}\rfloor$，相邻差望远镜求和后仅有两个端点偏差项。可得 $\liminf nR\ge A_0^2/(I_X+I_L)$，包括允许偏差的估计器。取 $0<v_0<\varepsilon$、$\pi_0=v_0/(1-z_0),\pi_2=v_0/(z_2-1)$，其余为 $\pi_1$。先固定内部参数和方向作有理逼近及共同整数放大，再让 $z_0\downarrow0,z_2\uparrow\infty$。方向 $d_0=-v_0(1-v_0),d_2=v_0/z_2,d_1=-d_0-d_2$ 使 $A_0,I_X+I_L$ 同趋 $v_0(2-v_0)$，再令 $v_0\uparrow\varepsilon$ 得下界。

这证明受限码字类与完整观测在该极限下首项一致。下界要求可自由选择有界分数表的难例。不能据此断言固定 Qwen、固定 24 位、固定词表或每位置仅一次访问达到该常数。允许任意编码整行 $q$ 或根据时钟挑选样本，也会改变许可模型。

## 3. 固定词表案例

### 3.1 同概率、同目标及同 MC 方差的反转

令 $M=151936$，分成四组，各 $m=37984$ 个动作，组内概率均匀。下面的 $p,q$ 表示各组总质量。给组 $j$ 的每个动作同一标量分数。
$$
p=(0.0795,0.0795,0.4205,0.4205),\qquad
q=(0.001,0.001,0.499,0.499),\qquad
s_j=u_j/2+0.01(\mathbf1_{j\le2}-0.159).
$$
采用两张表 $u_A=(1,-1,0,0)$ 和 $u_B=(0,0,1/\sqrt{499},-1/\sqrt{499})$。二者均有 $|s|\le1$，$\mu_p=0$，$\mu_q=-0.00157$，$\mathrm{TV}=0.157$，$V_q=0.0005001996$。二者可由仿射 logit $\log p_i+\theta s_i$ 使用逐动作 $p_i$ 实现。固定 $R=4096,\gamma=0.73780791355$，展示一次调用及 $n=16,k=4$ 时的风险。后三列为 $n$ 乘估计量的 MSE，便于与单行比较。

| 表 | 位数 | 单行 MSE | 单行 / MC | $R(b_0)$ | $nR_{\rm split}$ | $nR_{\rm cross}$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 24 | 0.020549239 | 41.0821 | 0.020548377 | 0.034142243 | 0.021897315 |
| A | 32 | 0.021356777 | 42.6965 | 0.021355846 | 0.035477384 | 0.022756492 |
| B | 24 | 0.000088362 | 0.17665 | 0.000087501 | 0.000118860 | 0.000087996 |
| B | 32 | 0.000079525 | 0.15899 | 0.000078595 | 0.000107080 | 0.000079113 |

**解析符号核对。** 两档均有 $w>0.997,B<8.32,r>0.925$。前两组逐组的正部质量 $\delta_j=rp_j-q_j>0.0725$，后两组没有正部。对表 A，仅落选项方差就给出
$$
R_{\rm one}\ \ge\ w\gamma^2(1-1/m)e^{-8.32\times0.08/m}\,0.0725\,(s_1^2+s_2^2)
>0.01962>39 V_q .
$$
此处用 $1-e^{-x}\ge x e^{-x}$，每组至少 $m-1$ 项落选，窗内 $ET=1$。对表 B，后两组 $0\le f_i<0.43$，前两组均 $s_i=0.00841$。依次以获胜项二阶矩、落选噪声、时间方差和回退项上界得到
$$
R_{\rm one}\le
0.43^2(0.0005+0.00159^2)+0.002(0.00841)^2
+0.738^2[0.157(0.00841)^2+(0.157\times0.00841)^2]
+0.003(0.000501)<0.22 V_q.
$$
这说明单位有界表的绝对风险上界不能当作相对 MC 的逐表改善率。两表均满足单位限制且同一 TV，效应方向仍由梯度落在何处决定。

### 3.2 计算复核

下面直接在赢家类别、给定获胜时间及给定抖动余数下算一阶和二阶矩。完全积分掉每个落选动作的条件指数残差，每组落选数为 $m-\mathbf1_{j=X}$。时间与余数用 Gauss–Legendre 求积，32 与 48 个节点的两次计算在所列口径上绝对差小于 $10^{-9}$。量化阈值在两种配置下都不穿过密度比折点。采用 Python 3.11、NumPy 2.3.1。

~~~python
from math import exp, expm1, log
from numpy.polynomial.legendre import leggauss

q = (.001, .001, .499, .499)
p = (.0795, .0795, .4205, .4205)

def risk(K, signs, gamma=.73780791355, n=16, k=4, points=32):
    m = 37984
    scores = [x/2 + .01*(int(i < 2) - .159) for i,x in enumerate(signs)]
    mp = sum(y*x for y,x in zip(p,scores))
    mq = sum(y*x for y,x in zip(q,scores))
    vq = sum(y*(x-mq)**2 for y,x in zip(q,scores))
    R = 4096
    A = log(R)/(R-1)
    B = R*A
    w = exp(-A) - exp(-B)
    h = log(R)/K
    rho = -expm1(-h)/h
    grid = [((x+1)/2, y/2) for x,y in zip(*leggauss(points))]
    risk_one = (1-w)*vq
    eh = ez = eh2 = eb = eb2 = ehb = ehz = 0.
    for u, wu in grid:
        r = exp(-h*u)
        d = [max(0.,r*a-b) for a,b in zip(p,q)]
        vector = sum(a*b for a,b in zip(d,scores))
        for v, wv in grid:
            T = A + (B-A)*v
            H = T*r/rho - 1
            for i, x in enumerate(scores):
                weight = q[i]*wu*wv*(B-A)*exp(-T)
                variance = sum(-z*z*(m-int(j==i))*expm1(-T*d[j]/m)
                               for j,z in enumerate(scores))
                L = T*vector
                e = gamma*rho*mp + (1-gamma*min(1.,r*p[i]/q[i]))*x-gamma*L-mq
                risk_one += weight*(e**2 + gamma**2*variance)
                ez += weight*e
                eh += weight*H
                eh2 += weight*H**2
                eb += weight*L/w
                eb2 += weight*(L**2+variance)/w**2
                ehb += weight*H*L/w
                ehz += weight*H*e
    assert max(abs(eh),abs(ez)) < 1.e-11
    oracle = risk_one + 2*gamma*eb*ehz + gamma**2*eb**2*eh2
    extra = gamma**2 * eh2 * (eb2-eb**2)
    split = n*(oracle+extra/k)/(n-k)
    paired = oracle + (extra+gamma**2*ehb**2)/(n-1)
    return (vq, risk_one, risk_one/vq, oracle, split, paired, gamma*ehb)

b = 1/(499**.5)
for K in (108,28266):
    for signs in [(1,-1,0,0), (0,0,b,-b)]:
        r = risk(K,signs)
        other = risk(K,signs,points=48)
        assert max(abs(x-y) for x,y in zip(r,other)) < 1.e-9
        print(K,signs,*(round(x,9) for x in r))
~~~

另用三个等概率离散行核对 (A)、(B) 的代数，不借用时钟连续性。这里各元组分别对应 $Z-\mu_q,H,Q$。遍历 $n=2,\ldots,6$ 的 1,089 个有序样本，三项恒等式均通过，输出依次为 $73/24,1/4,1/2$，含对角交叉项时确有 $1/(2n)$ 的偏差。

~~~python
from itertools import product
from fractions import Fraction as F
g = F(3,4)
# Rows have equal mass. EH=0, EL!=0 and E(HL)!=0.
rows = [(F(1), F(-1), F(0)), (F(2), F(0), F(1)), (F(-3), F(1), F(2))]
mean = lambda values: sum(values, F(0)) / 3
b = mean(l for z,h,l in rows)
oracle = mean((z+g*h*b)**2 for z,h,l in rows)
extra = g*g*mean(h*h for z,h,l in rows)*mean((l-b)**2 for z,h,l in rows)
diag = g*mean(h*l for z,h,l in rows)
for n in range(2,7):
    k = 1
    split = cross = unsafe = F(0)
    for seq in product(rows, repeat=n):
        fit = seq[0][2]
        split += (sum(z+g*h*fit for z,h,l in seq[1:])/(n-k))**2
        sz, sh, sl = (sum(part) for part in zip(*seq))
        mixed = sum(h*l for z,h,l in seq)
        cross += (sz/n + g*(sh*sl-mixed)/(n*(n-1)))**2
        unsafe += sz/n+g*sh*sl/(n*n)
    assert split/3**n == (oracle+extra/k)/(n-k)
    assert cross/3**n == oracle/n+(extra+diag**2)/(n*(n-1))
    assert unsafe/3**n == diag/n
print(oracle, extra, diag)
~~~

## 4. 反向、接口与费用

- **系数。** 全表 $s_i=\nabla\log p_i$，$\mu_p=0$。窗内取 $a=f_X e_X-\gamma L$，窗外 $a=e_X$。若 $J$ 是学习器 logits 的 Jacobian，候选中心是 $J^\top[a-(\mathbf1^\top a)p]$。从已选主动作分数中减去该估计，得到 $J^\top[e_y-a+(\mathbf1^\top a-1)p]$，与修订后的 §2 一致。加任意共同 logit 偏移时导数应为零，故反传系数和应在数值误差内为零。仅加入常数 $\gamma\rho p$ 一般无法通过此检查。所给 $a$ 可有负值，避免将它传入只接受概率的归一检查。若换成子集、温度或其他表，重新展开对应的分数。
- **量纲。** 公式 (2)、(A)、(B) 对任意固定有限向量表适用。式 (3) 及首项常数使用 $\|s_i\|\le1$。若同节点上限 $L_h$ 可得，将该节点单位表上界乘 $L_h^2$，再乘 $A_h^2\tau_h^2$。实测长向量无需先找 $L_h$，可直接用两份独立副本测完整梯度。两个固定表的上界比较不足以判定实际学习收益。
- **布局。** 复查修订后的 [主稿](clock_packet.md) 与[精度稿](packet_audit.md)均用零基 $X+MJ$，以 $M$ 的商余数解码。$M=151936$ 时，$J=K+1,X=M-1$ 的最大合法码字在 24、32 位档分别为 16,712,959 和 4,294,926,847，无符号小端十六进制依次为 ff04ff、ff61ffff。更大的同宽码字须判无效。生产测试需同时验证重放的整行时钟、抖动、分箱边界与同一主轨迹的重放摘要。
- **同字节。** 允许跨位置打包时，每 $N$ 个访问以 $bN$ 位为预算，18 位纯编号可以再给 $m'=\lfloor bN/18\rfloor-N$ 个访问各一次独立抽样。以与梯度和辅助流独立的公开顺序等概率选这 $m'$ 个访问，采用两次均值。给定主日志，风险正好是每位置一次纯 MC 的 $1-m'/(2N)$ 倍。以旧 $N=409229$ 作载荷换算，24 和 32 位可再传 136,409 和 318,289 个编号，对应 0.83333 和 0.61111 倍风险。此处假设允许把全部访问合包，实际逐题、逐微批或有元数据时必须按真实包长重算。还应保留同赢家的单编号 MC 和只用共享乱数的控制项。
- **全参计量。** 一份完整参考，加上两份独立副本各自的候选误差与同赢家 MC 误差，需五个整组 VJP。增加同载荷紧凑编号 MC 两份则需七个，再加共享时钟控制两份则需九个。主方案每访问一次，复本用于审计，不能把两次测量作为一次部署成本。只有同一节点实际有 $n\ge2$ 行时才能运行交叉修正。既有三对卡慢种子预算下七、九向量的均值分项分别 4.61、5.75 小时，另计实际随机数、传输、设备同步、只读加载和工程验收。见[历史预算](trial_design.md)。
- **使用范围。** 行内落选补偿的激活数量可很低，扫描时钟、读取 $p$、反向与通信仍须实测。若公开流依靠统一 PRNG 根和键约定重放，记录一次性和逐行开销。主日志原始随机流与任何辅助流应独立。比较同版整行重放、实际端到端时间与固定字节。全参数 MSE 因子只衡量固定组恢复，在重新裁剪和更新后需要另算位移。

本轮对应主稿 LF 文本 SHA-256 为 `59fc039748eaeff80d1af18989545154c0d41c26efd6ba5722ea7990bed0fbdb`。全交叉式为本轮独立推导，尚待第二位审查者复核。
