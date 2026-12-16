# 151,936 个动作上，单行有限消息与纯赢家的严格风险分离

2026-12-16 · 路线一 · 有限样本数学证书，供独立核对。本文直接使用有限词表和单次辅助调用，补充 [clock_limits.md §9](clock_limits.md) 的大支持结果。配套标准库程序在文末。

## 1. 问题和结论

固定主日志与一个待估计的前缀。词表长度 $M=151936$，**已知参考分布 $p_i=1/M$**。行为律 $q_i>0$ 满足 $\mathrm{TV}(p,q)\le x$。分数表 $s_i$ 已提供，可取任意欧氏向量，$\|s_i\|\le1$。目标为 $\mu=\sum_iq_i s_i$。只用一行新的、独立的连续标准指数时钟 $E$，赢家 $X=\arg\min_i E_i/q_i$。估计器可以使用独立随机性。

- G 观察全部 $E$ 和 $X$。
- J 另观察准确赢家概率 $q_X$，仅作证明中的加强观测。
- 定长协议观察同一个 $E$、独立公开抖动和 [clock_packet.md §1–2](clock_packet.md) 的单行定长码字，包含 $X$ 和赢家时间的量化状态。$R=4096$，24 位与 32 位分别取 $K=108,28266$。

各风险定义为 $R=\inf_T\sup_{q,s}E_{q,s}\|\widehat\mu_T-\mu_q\|^2$，其中内层上确界取所有允许的 $(q,s)$，并且只对逐表无偏的估计器 $T$ 取下确界。无偏要求在固定主日志后对全部辅助随机性平均。直接用同一固定的平衡标量表 $s_i\in\{-1,+1\}$、两值各占一半，也得到下表的 G 下界。对应的 learner 可取 $\theta=0$ 处的线性 logits $\theta s_i$。两档上界允许任意单位有界表，分数均值可以不为零。

| TV 半径 $x$ | G 风险严格大于 | 24 位风险至多 | 32 位风险至多 |
| --- | ---: | ---: | ---: |
| $1/25$ | 0.10118 | 0.08426 | 0.08195 |
| $1/10$ | 0.23440 | 0.20353 | 0.19973 |
| $23/125$ | 0.38983 | 0.36206 | 0.35708 |
| $1/5$ | 0.41580 | 0.39073 | 0.38564 |
| $1/4$ | 0.49122 | 0.47652 | 0.47129 |

**有限结论。** 24 位和 32 位在全部五个半径，对 G 的所有逐表无偏算法获得严格的最坏风险分离。最窄的已证差距出现在 $1/4$ 的 24 位比较，超过 $0.01470$。

词表规模取自本项目。参考律、分数和相容行为分布是理论构造。旧轨迹逐 token 平均 TV 无法证明这里的逐表半径约束。该证书限于均匀参考、单行辅助调用、连续共享随机数、精确运算、统一无偏与最坏表。固定权重的全参数误差、真实设备性能和训练效果仍需独立实验。等字节但允许更多次辅助调用时，另有 [14 行压缩对照](clock_limits.md)。

## 2. 先验与风险转换

### 2.1 严格正质量和零点极限

将 $M$ 个动作分为三类，计数 $A,B,C$，权重 $a=A/M,b=B/M,c=C/M$。取 $A=\lfloor xM\rfloor$，其余及方向参数按下表，$B=M-A-C$。令 $r=1+A/C$。每个编号的类别为 $J_i\in\{0,1,2\}$，行为质量为 $z_{J_i}/M$，其中
$$
 z_0=\zeta,\qquad z_1=1,\qquad z_2=1+(1-\zeta) A/C,\qquad 0<\zeta<1 .
$$
每一张表都严格正且精确归一，TV 为 $a(1-\zeta)\le x$。

| $x$ | $A$ | $B$ | $C$ | $l$ |
| --- | ---: | ---: | ---: | ---: |
| $1/25$ | 6077 | 140997 | 4862 | $49/100$ |
| $1/10$ | 15193 | 129147 | 7596 | $19/40$ |
| $23/125$ | 27956 | 114661 | 9319 | $9/20$ |
| $1/5$ | 30387 | 111420 | 10129 | $9/20$ |
| $1/4$ | 37984 | 104456 | 9496 | $7/16$ |

给每个编号固定分数 $\sigma_i=\pm1$，正负各一半。记
$$
 d_0=-l/a,\qquad d_2=(1-l)/a,\qquad
 d_1=-(Ad_0+Cd_2)/B,\qquad
 Z=\sum_i \sigma_i d_{J_i}.
$$
$d_j$ 是类别倾斜的系数，与 [clock_limits.md §9](clock_limits.md) 中的概率导数相差类别权重因子。令置换先验在所有相容标号上的密度正比于 $\exp(\theta Z)$。$\theta=0$ 时为均匀置换，$Z$ 是完整得分。记 $\kappa=M/(M-1)$。由 $\sum_i\sigma_i=0$，无放回二阶矩给出
$$
 E_0\mu=0,\qquad
 g'(0)=E_0(\mu Z)=\kappa(1-\zeta),\qquad
 \operatorname{Var}_0\mu=\frac{(1-\zeta)^2}{M-1}(b+r^2c-1), \tag{1}
$$
这里 $g(\theta)=E_\theta\mu$。例如 $\sum_j\pi_j z_jd_j=1-\zeta$，$\pi=(a,b,c)$。不同编号的对应交叉矩是同编号矩的 $-1/(M-1)$，故导数得到系数 $\kappa$。

对观测 $D_G=(E,X)$，可见得分为 $S_G=E_0[Z\mid D_G]$，Fisher 信息 $I_G=E_0S_G^2$。逐表无偏保证 $E_\theta\hat\mu=g(\theta)$。对有限先验求导后用 Cauchy–Schwarz，
$$
 \sup_q E_q(\hat\mu-\mu)^2\ \ge\
 \frac{\kappa^2(1-\zeta)^2}{I_G(\zeta)}
 -\frac{(1-\zeta)^2}{M-1}(b+r^2c-1). \tag{2}
$$
减项来自 $\operatorname{Var}_0\hat\mu=E_0(\hat\mu-\mu)^2+\operatorname{Var}_0\mu$。方差无穷时下界自然成立。独立附加随机性不改变可见得分。

下面仅对 $I_G(\zeta)$ 令 $\zeta\downarrow0$。给定时钟时，全部有限种类别排列各自的赢家在充分小的 $\zeta$ 下均与倍率 $(0,1,r)$ 的赢家相同，连续时钟保证几乎处处无平分。零倍率动作按永远落选处理。给定时钟，所有相容排列等概率，得分有界，故支配收敛给 $I_G(\zeta)\to I_G(0)$。此步骤无需估计器在零质量边界连续，也没有对零概率表要求无偏。只要得到 $I_G(0)\le U_G$，即得
$$
 \boxed{R_G^{\rm ub}\ge \kappa^2/U_G-(b+r^2c-1)/(M-1).} \tag{3}
$$

### 2.2 平衡符号引理

若条件于不含编号身份的赢家类别或区间计数，某个后验得分写作 $\sum_i\sigma_i m_i$，$\sum m_i=0$，系数向量在编号上均匀置换，则
$$
 E\!\left[\left(\sum_i\sigma_i m_i\right)^2\biggm|\{m_i\}\right]
 =\kappa\sum_i m_i^2. \tag{4}
$$
因为置换后不同编号乘积均值等于 $-\sum m_i^2/[M(M-1)]$。$\theta=0$ 下 $E$ 与类别的联合分布对编号交换对称。即使估计器预先知道 $\sigma_i$，仍须在零点对所有编号的实际概率求信息平均。同一式还可用于两种相容解释的后验得分差。

## 3. 观察准确赢家概率时的信息上界

记 $D_J=(E,X,J_X)$，$S_J=E_0[Z\mid D_J]$，$I_J=E_0 S_J^2$，在本节均取倍率 $(0,1,r)$。给定 $E,X,J_X$，未赢的动作只受倍率上限约束。真实赢家时刻 $T=\min_i M E_i/z_{J_i}$ 独立于赢家类别，服从标准指数。赢家类别 $w=1,2$ 的概率分别为 $b,rc$。令 $U_i=M E_i$。给定赢家、类别表和 $T$，每个未赢 $U_i$ 是 $T z_{J_i}$ 加独立的速率 $1/M$ 指数。记
$$
 h=\#\{U_i<T:i\ne X\},\quad
 k=\#\{T\le U_i<rT:i\ne X\}.
$$
第一组必须为低类，第二组只能是低或普通类。以 $\bar d$ 记第二组中每个编号的后验系数均值。由已知计数和无放回交换性，
$$
 \bar d=\frac{-Cd_2-hd_0-\mathbf1_{\{w=1\}}d_1}
               {M-C-h-\mathbf1_{\{w=1\}}}.
$$
其余动作系数均值由和为零确定。故 (4) 中系数平方和为
$$
 d_w^2+h d_0^2+k\bar d^2+
 \frac{(d_w+h d_0+k\bar d)^2}{M-1-h-k}. \tag{5}
$$
仅在 $h+k\le H=180$ 时使用 (5)。对表中全部五组，$d_0<0,d_1,d_2>0,H|d_0|<Cd_2$，故 $|\bar d|\le\nu=(Cd_2+d_1)/(M-C-1-H)$。

给定 $T$、类别和赢家，$h$ 和 $k$ 各自是独立 Bernoulli 之和，彼此可以相关。第一组只有 $A$ 个低类动作可能进入，单项概率至多 $T/M$。第二组只有 $M-C$ 个非高类动作可能进入，单项概率至多 $(r-1)T/M$。令 $N=(1-c)(r-1)$，于是
$$
 Eh\le a,\quad Eh^2\le a+2a^2,\qquad
 Ek\le N,\quad Ek^2\le N+2N^2 .
$$
对 $h+k$，先把每个落选时钟的指数残差视为速率 $1/M$ 的 Poisson 过程首达时刻。前 $rT$ 内的总到达数支配 $h+k$，并由一个 $\operatorname{Pois}(rT)$ 变量支配。对 $T$ 的指数律积分得 $P(h+k>H)\le(r/(1+r))^{H+1}$。大尾事件上用系数平方和至多 $M\max_j d_j^2$。令 $W=bd_1^2+rcd_2^2$，利用 $(u+v+w)^2\le3(u^2+v^2+w^2)$，
$$
 I_J\le U_J:=\kappa\left[
 W+a d_0^2+N\nu^2+
 \frac{3\{W+(a+2a^2)d_0^2+(N+2N^2)\nu^2\}}{M-1-H}
 +M\max_j d_j^2\left(\frac r{1+r}\right)^{H+1}\right]. \tag{6}
$$

## 4. 隐藏赢家类别的严格损失

因为 $D_G$ 由 $D_J$ 删除类别得到，
$$
 I_G(0)=I_J-E_0\operatorname{Var}(S_J\mid D_G).
$$
在 $\theta=0$ 时固定某个**候选**赢家 $X$，条件于时钟。其缩放时钟为 $t=U_X$。把其他时钟分入四段
$$
 (0,t/r),\quad(t/r,t),\quad(t,rt),\quad(rt,\infty)
$$
，对应个数为 $h,i,j,M-1-k$，$k=h+i+j$。本节 $h,k$ 是新分段的局部计数，与 §3 分段分别计算。只取 $k<45$，以下分母均严格正。记 $(m)_d=m(m-1)\cdots(m-d+1)$。

给定时钟，候选以普通类别获胜的先验概率 $P_o$、以高类别获胜的先验概率 $P_h$ 分别为
$$
 P_o=\frac BM\,\frac{(A)_{h+i}(M-C-1-h-i)_j}{(M-1)_k},
\qquad
 P_h=\frac CM\,\frac{(A)_h(M-C-h)_i}{(M-1)_{h+i}} .\tag{7}
$$
第一种解释下，前两段必须为低、第三段不能为高。第二种解释下，第一段必须为低、第二段不能为高。后验系数表为

| 解释 | 赢家 | 第一段 | 第二段 | 第三段 | 第四段 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 普通 | $d_1$ | $d_0$ | $d_0$ | $u$ | $v$ |
| 高 | $d_2$ | $d_0$ | $u'$ | $v'$ | $v'$ |

其中
$$
\begin{aligned}
 u&=\frac{-Cd_2-d_1-(h+i)d_0}{M-C-1-h-i},&
 v&=\frac{-d_1-(h+i)d_0-ju}{M-1-k},\\
 u'&=\frac{-Cd_2-hd_0}{M-C-h},&
 v'&=\frac{-d_2-hd_0-iu'}{M-1-h-i}.
\end{aligned}
$$
由 (4)，两种解释的得分差平方按编号平均后为 $\kappa D_{hij}$，其中
$$
 D_{hij}=(d_1-d_2)^2+i(d_0-u')^2+j(u-v')^2+(M-1-k)(v-v')^2.
$$
给定候选已经胜出的条件类别概率分别为 $P_o/(P_o+P_h),P_h/(P_o+P_h)$。乘回它胜出的概率 $P_o+P_h$，方差中的权重是 $P_oP_h/(P_o+P_h)$。这里同时对每个可能的赢家求和，各赢家是观测中互斥的结果。

**区间积分的有理下界。** 每个 $U_i$ 的密度为 $e^{-u/M}/M$。候选时钟 $t$ 的密度先乘 $M$ 个候选，得 $e^{-t/M}$。前面三段的概率分别以下端到上端的区间宽度乘**右端密度**下界，第四段用真实的 $e^{-rt/M}$。候选及全部其他坐标的指数因子乘积至少为 $e^{-rt}$。对 $t^k e^{-rt}$ 积分得 $k!/r^{k+1}$，连同三个计数的多项系数，得到总测度下界
$$
 L_{hij}=
 \frac{(M-1)_k}{M^k}
 \frac{k!}{h!i!j!}
 \frac{(1/r)^h(1-1/r)^i(r-1)^j}{r^{k+1}} .\tag{8}
$$
只保留这些非负损失项可给出
$$
 I_G(0)\le U_G=U_J-
 \kappa\sum_{h+i+j<45}
 L_{hij}D_{hij}\frac{P_oP_h}{P_o+P_h}. \tag{9}
$$
每项向下取整至 $10^{-14}$ 后再求和，仍得到合法上界。总共 $\binom{47}3=16215$ 项，损失截断的取整误差小于 $1.622\times10^{-10}$。每组的求和结果见 §6。

## 5. 码字风险上界与比较口径

按[定长副码协议](clock_packet.md)及[独立复核](packet_audit.md)取参数。令 $A_0=\log(4096)/4095,\ B_0=4096A_0,\ w=e^{-A_0}-e^{-B_0}$，量化步长 $\Delta=\log(4096)/K$，$\rho=(1-e^{-\Delta})/\Delta,\ \nu_2=(1-e^{-2\Delta})/(2\Delta)$。

**收紧后的二次项。** 用 $u\in(0,1]$ 表示窗内的抖动倍率，$E u=\rho,E u^2=\nu_2$。在 [clock_packet.md 式 (2)](clock_packet.md) 中，赢家方差迹和落选补偿的方差迹合计至多 $E_p g(z)$，其中 $z=q_i/p_i$，且
$$
g(z)=z\{1-\gamma\min(1,u/z)\}^2+\gamma^2(u-z)_+ .
$$
第一项以二阶矩上界方差，第二项使用 $1-e^{-y}\le y$ 和窗内时间均值为 1。$g$ 在 $z\le u$ 时为 $\gamma^2u+(1-2\gamma)z$，在 $z\ge u$ 时为 $z-2\gamma u+\gamma^2u^2/z$。两段拼接处导数上跳 $2\gamma-\gamma^2\ge0$，故函数凸。对 $0\le z\le1$ 取端点弦线，对 $z>1$ 取极限斜率 1，利用 $t=E_p(1-z)_+=E_p(z-1)_+$ 得
$$
 E_p g(z)\le (1-t)(1-\gamma u)^2+t\gamma^2u+t .
$$
对 $u$ 平均，另把两项尺度方差分别用 $\gamma^2(1-A_0B_0)\nu_2t^2$ 和 $\gamma^2(\nu_2-\rho^2)$ 界住。所得式随 $t\in[0,x]$ 非降，因为 $\rho\ge\nu_2$。令
$$
 Q_x=(1-x)\nu_2+x\rho+(1-A_0B_0)\nu_2 x^2+\nu_2-\rho^2,\qquad
 \gamma=\min\{1,\rho(1-x)/Q_x\}.
$$
单位有界表的最坏风险至多 $1-w[2\rho(1-x)\gamma-Q_x\gamma^2]$，窗外回退已包含。这个上界对 TV 球内的有限表逐项成立。程序用 $\log2=2\operatorname{atanh}(1/3)$ 的正项级数和等比余项上界、指数负幂的交错级数，将 $\rho,w$ 向下、$Q_x$ 向上夹逼。采用由这些有理边界算出的略小 $\gamma$ 也可得到相应保守上界。$M(K+2)$ 状态在两档下分别可编码于 24 和 32 位。

这个比较展示的是相同一次辅助竞争下的额外概率信息价值。只传赢家可用 18 位编号，也可以按整字对齐。若允许重新安排整批码字或用更多行竞争，需按对应权限另作比较。均匀 $p$ 是为了构造精确的有限维反例。即使有真实模型的 TV 摘要，也不能据此认定其满足表内下界。

## 6. 可复制算术

Python 3.11 标准库。程序先对 $M=8$ 的全部 560 个相容标号，逐项核验 40 个计数与解释组合的概率和系数表。随后对 $M=151936$ 计算每组 (6) 至 (9)。代码中的浮点数仅供打印，结论基于精确分数和向保守方向的取整。五组 $10^{14}$ 倍的向下取整损失和为

~~~text
804900460981008
232335717818336
92945224869729
82956950004407
52481663652229
~~~

~~~python
from fractions import Fraction as F
from itertools import permutations
from math import comb, factorial, perm


def weights(M, A, C, l):
    B = M - A - C
    z = 1 + F(A, C)
    a = F(A, M)
    lo, hi = -l/a, (1-l)/a
    mid = -(A*lo + C*hi)/B
    assert A*lo + B*mid + C*hi == 0
    assert B*mid + C*z*hi == M
    return z, lo, mid, hi


def observation(M, A, C, l, h, i, j):
    """Prior masses and posterior label means in the two explanations."""
    r, lo, mid, hi = weights(M, A, C, l)
    B = M-A-C
    k = h+i+j
    assert A >= h+i and M-C-1 >= k and M-1 > k
    ordinary = F(B*perm(A,h+i)*perm(M-C-1-h-i,j), M*perm(M-1,k))
    high = F(C*perm(A,h)*perm(M-C-h,i), M*perm(M-1,h+i))
    mu = (-C*hi-mid-(h+i)*lo)/(M-C-1-h-i)
    nu = (-C*hi-h*lo)/(M-C-h)
    end_o = -(mid+(h+i)*lo+j*mu)/(M-1-k)
    end_h = -(hi+h*lo+i*nu)/(M-1-h-i)
    return ordinary, high, (mid,lo,lo,mu,end_o), (hi,lo,nu,end_h,end_h)


def check_small():
    M, A, C, l = 8, 3, 2, F(9,20)
    r, lo, mid, hi = weights(M, A, C, l)
    rows = set(permutations([0]*A + [1]*(M-A-C) + [2]*C))
    assert len(rows) == 560
    count = 0
    for h in range(4):
        for i in range(4-h):
            for j in range(4-h-i):
                group = [0]+[1]*h+[2]*i+[3]*j+[4]*(M-1-h-i-j)
                po, ph, so, sh = observation(M,A,C,l,h,i,j)
                for winner, prob, means in [(1,po,so), (2,ph,sh)]:
                    caps = (winner,0,0,1,2) if winner==1 else (winner,0,1,2,2)
                    compatible = [row for row in rows if row[0]==winner and
                                  all(c<=caps[g] for c,g in zip(row,group))]
                    assert F(len(compatible),len(rows)) == prob
                    for t,g in enumerate(group):
                        full = sum((lo,mid,hi)[row[t]] for row in compatible)
                        assert full == len(compatible)*means[g]
                    count += 1
    return len(rows), count


def bound(M, A, C, l, cutoff=45, H=180):
    B = M-A-C
    r, lo, mid, hi = weights(M,A,C,l)
    a, b, c = F(A,M), F(B,M), F(C,M)
    assert B>0 and M%2==0 and A>=cutoff and M-C-1>H>=cutoff
    assert lo<0 and mid>0 and hi>0 and H*(-lo)<C*hi
    scale = F(M,M-1)
    N = (1-c)*(r-1)
    nu = (C*hi+mid)/(M-C-1-H)
    win = b*mid**2+r*c*hi**2
    tail = M*max(-lo,mid,hi)**2*(r/(1+r))**(H+1)
    rest = 3*(win+(a+2*a*a)*lo**2+(N+2*N*N)*nu**2)/(M-1-H)
    upper_j = scale*(win+a*lo**2+N*nu**2+rest+tail)
    target_variance = (b+r*r*c-1)/(M-1)
    unit = 10**14
    loss_units = 0
    for k in range(cutoff):
        integral = F(perm(M-1,k), M**k) / r**(k+1)
        for h in range(k+1):
            prefix = integral*comb(k,h) / r**h
            for i in range(k-h+1):
                j = k-h-i
                po, ph, so, sh = observation(M,A,C,l,h,i,j)
                norm2 = ((so[0]-sh[0])**2 + i*(so[2]-sh[2])**2
                         + j*(so[3]-sh[3])**2 + (M-1-k)*(so[4]-sh[4])**2)
                lower_mass = prefix*comb(k-h,i)*(1-1/r)**i*(r-1)**j
                term = lower_mass * norm2 * po * ph / (po+ph)
                loss_units += (term.numerator*unit)//term.denominator
    loss = F(loss_units,unit)
    upper_g = upper_j - scale*loss
    assert 0 < upper_g < upper_j
    risk = scale**2/upper_g - target_variance
    return (upper_j, loss_units, upper_g, risk)

cases = [
    (F(1,25), 6077, 4862, F(49,100), 10118),
    (F(1,10), 15193, 7596, F(19,40), 23440),
    (F(23,125), 27956, 9319, F(9,20), 38983),
    (F(1,5), 30387, 10129, F(9,20), 41580),
    (F(1,4), 37984, 9496, F(7,16), 49122),
]
M = 151936
print("small",check_small())
for x,A,C,l,lower in cases:
    assert F(A,M)<=x
    ij,loss,ig,risk = bound(M,A,C,l)
    assert risk>F(lower,100000)
    print(x, loss, (risk*100000)//1, float(ij), float(ig), float(risk),flush=True)

from math import factorial

def inverse_exp_bounds(a,b):
    assert 0 <= a <= b < 1
    def partial(x,n):
        return sum((-x)**j / factorial(j) for j in range(n+1))
    return partial(b,9), partial(a,10)

log_lo = sum(F(2,(2*i+1)*3**(2*i+1)) for i in range(13))
log_hi = log_lo + F(9,4*27*3**27)
A0,A1 = 12*log_lo/4095,12*log_hi/4095
win_lo = F(4095,4096)*inverse_exp_bounds(A0,A1)[0]
time_var_hi = 1-4096*A0*A0
for k in (108,28266):
    assert M*(k+2) <= 2**(24 if k==108 else 32)
    h0,h1 = 12*log_lo/k,12*log_hi/k
    rho_lo = (1-inverse_exp_bounds(h0,h1)[1])/h1
    rho_hi = (1-inverse_exp_bounds(h0,h1)[0])/h0
    nu_hi = (1-inverse_exp_bounds(2*h0,2*h1)[0])/(2*h0)
    printed=[]
    for x,A,C,l,lower in cases:
        quad = (1-x)*nu_hi + x*rho_hi + time_var_hi*nu_hi*x*x + nu_hi-rho_lo*rho_lo
        gamma = min(F(1), rho_lo*(1-x)/quad)
        assert 0<gamma<=1
        upper = 1-win_lo*(2*rho_lo*(1-x)*gamma-quad*gamma*gamma)
        rounded = -((-100000*upper)//1)
        assert rounded < lower
        printed.append(rounded)
    print(k, printed)
~~~

末两行上界乘 $10^5$ 并向上取整，预期输出如下。

~~~text
108 [8426, 20353, 36206, 39073, 47652]
28266 [8195, 19973, 35708, 38564, 47129]
~~~
