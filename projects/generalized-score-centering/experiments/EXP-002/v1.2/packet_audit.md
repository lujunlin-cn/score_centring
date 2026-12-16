# 有限码字与公开时钟的独立复核

2026-12-16 · EXP-002 v1.2 · 解析式、历史日志代入与有限随机位误差。对象为同一已实现的固定组、同一组前缀、每次访问独立辅助行。本文沿用[单行联合观测](race_constant.md)与[加权 TV 复算](weighted_tv.md)的记号和假设。

**复核结论。** 对精确实数运算且独立连续的公开随机数，24 位和 32 位码字均能给出条件无偏的单次辅助估计。这里的条件是固定全部主日志，仍对本次辅助时钟和公共抖动取平均。仅固定码字长度不足以保证有限精度实现无偏。按历史 A32 的校准系数，留出集单位有界表的 MSE 上界除以 $W=\sum_{it}a_i^2$ 后分别为 **0.40570942 和 0.38544361**。数值基于真实的 TV 摘要、长度和奖励，实际 Qwen 的完整参数梯度风险仍需观测。

## 1. 码字、条件律和恢复

令概率表 $q,p$ 严格正、词表大小 $M$、分数向量 $s_i$ 固定、$\mu_p=\sum_i p_i s_i$ 可得。辅助时钟 $E_i$ 独立服从标准指数分布，$X=\arg\min_i E_i/q_i$，$T=E_X/q_X$。则 $X\sim q$，$T\sim\mathrm{Exp}(1)$，两者独立。给定 $(X,T)$，落选者 $E_i=Tq_i+Z_i$，$Z_i$ 独立标准指数。再取全新公共 $U\sim\mathrm{Unif}[0,1)$，与全部时钟和主日志独立。

给定 $R>1$，$A=\log(R)/(R-1)$，$B=RA$，$\mathcal A=\{A\le T\le B\}$，$\pi=P(\mathcal A)=e^{-A}-e^{-B}$。因 $Ae^{-A}=Be^{-B}$，在区间上积分 $t e^{-t},t^2 e^{-t}$ 得

$$
E[T\mid\mathcal A]=1,\qquad E[T^2\mid\mathcal A]=2-AB,\qquad
\operatorname{Var}(T\mid\mathcal A)=1-AB .
$$

用 $b$ 位协议，$K=\lfloor 2^b/M\rfloor-2\ge1$，$h=\log(R)/K$。活跃时编码

$$
J=\left\lfloor\frac{\log(T/A)}h+U\right\rfloor,\qquad
C=Ae^{h(J-U)},\qquad r=C/T.
$$

$J\in\{0,\ldots,K\}$，非活跃时约定 $J=K+1$，回退输出 $s_X$。以零基 $X$ 传一个无符号整数 $X+MJ$，可解码所有 $M(K+2)$ 个状态，未使用码字应拒绝。编码器和解码器预先共享整行独立时钟及 $U$。单独传输这些随机数时须另计费用。

**量化的关键。** 对任意固定时钟行，$D_*=\{\log(T/A)/h+U\}$ 仍均匀，花括号表示小数部分。因此在 $\mathcal A$ 内，$r=e^{-hD_*}$ 与 $(X,T)$ 及落选残差独立，$e^{-h}<r\le1$。接收方知道 $C$ 而不需知道 $r$。记

$$
\rho=E r=(1-e^{-h})/h,\quad
\nu=E r^2=(1-e^{-2h})/(2h),\quad
\sigma_r^2=\nu-\rho^2 .
$$

这些等式均在活跃条件下使用。给定公共 $U$、给定码字或复用同一抖动时，独立性未必成立。若所有访问复用同一个 $U$，即使每一项保持边际无偏，组 MSE 仍需重新考察交叉项。

对 $0\le\gamma\le1$，解码器在活跃时计算

$$
\begin{aligned}
f_X &=1-\gamma\min(1,Cp_X/E_X),\\
L_X &=(Cp_X-E_X)_+,\\
L_i &=\mathbf1_{\{E_i<Cp_i\}}(1+Cp_i-E_i),\quad i\ne X,\\
Y &=\gamma\rho\mu_p+ f_X s_X-\gamma\sum_i L_i s_i .
\end{aligned}
$$

此处要求 $E_X>0$，连续理论下该事件概率 1。编码时 $T$ 要用真实归一化行为律，不能将未知原始行和静默取为 1。上述恢复不调用 $q_X$。$\mu_p$ 可由完整学习侧概率表计算，若选择普通 log-prob 梯度且计算精确则为零。

## 2. 无偏性与精确的风险分解

分析时定义 $m_i(r)=\min(q_i,rp_i)$，$d_i(r)=(rp_i-q_i)_+$，$d(r)=\sum_i d_i(r)$，$D(r)=\sum_i d_i(r)s_i$，$f_i(r)=1-\gamma m_i(r)/q_i$。对固定 $r$，$\sum m_i=r-d(r)$。在给定 $(\mathcal A,X,T,r)$ 后，赢家的 $L_X$ 直接等于 $T d_X(r)$，落选项由 $Z_i$ 决定。对 $x=T d_i(r)$ 积分即得

$$
E L_i=x,\quad \operatorname{Var} L_i=1-e^{-x}\quad (i\ne X).
$$

故活跃输出在给定 $X,T,r$ 时的均值为 $\gamma\rho\mu_p+f_X(r)s_X-\gamma T D(r)$。对 $X$ 再平均给

$$
\mu_q+\gamma(\rho-r)\mu_p+\gamma(1-T)D(r).
$$

先对 $T$ 积分消去最后一项，再对 $r$ 积分消去第二项。因此两条分支各自无偏。活跃分支的修正必须加回 $\gamma\rho\mu_p$。若误用 $\gamma\mu_p$，整行偏差为 $\pi\gamma(1-\rho)\mu_p$。取常数表 $s_i=1$ 即可验证这一点。

写 $V_q=\operatorname{trCov}_q(s)$，令 $F(d)=E[e^{-Td}\mid\mathcal A]=(e^{-(1+d)A}-e^{-(1+d)B})/((1+d)\pi)$。依次使用落选残差的条件独立性、$X$ 与 $T,r$ 独立及两分支具有相同均值，得到

$$
\begin{aligned}
\mathcal R_{\rm active}
={}&E_r\operatorname{trCov}_q(f_X(r)s_X)
+\gamma^2(1-AB)E_r\|D(r)\|^2
+\gamma^2\sigma_r^2\|\mu_p\|^2\\
&+\gamma^2 E_r\sum_i(1-q_i)\left[1-F(d_i(r))\right]\|s_i\|^2,\\
\mathcal R_{\rm packet}
={}&(1-\pi)V_q+\pi\mathcal R_{\rm active}.
\end{aligned}
$$

这给出固定概率及分数表的精确方差迹，允许共享参数。将各个平方范数换为外积即得协方差矩阵。采用 $\gamma=0$ 退化到普通 MC。若 $q=p$ 且 $\mu_p=0$，活跃时 $Y=(1-\gamma r)s_X$，风险为 $(1-2\gamma\rho+\gamma^2\nu)V_q$。单位系数下仍有量化噪声及回退风险。公开时钟且精确赢家概率的估计器在同一极限可以完全消去这项，见[精确接口](race_constant.md)。

## 3. 单位表风险上界

设 $\|s_i\|\le1$，$t=\mathrm{TV}(p,q)$。逐项有 $d_i(r)\le r(p_i-q_i)_+$，即 $d(r)\le rt$。因此

$$
E_q f_X(r)^2\le1-(2\gamma-\gamma^2)(r-d(r)),\quad
\|D(r)\|^2\le r^2t^2,\quad
1-F(d_i)\le E[T\mid\mathcal A]d_i=d_i .
$$

第一项与落选项的 $d(r)$ 系数加总为 $2\gamma$。带回 §2 后，复核得

$$
\boxed{\mathcal R_{\rm active}
\le1-2\gamma\rho(1-t)
+\gamma^2[\rho+(1-AB)\nu t^2+\sigma_r^2\|\mu_p\|^2].}
$$

取 $V_q\le1$ 并计入回退。跨前缀选择独立辅助行和抖动，位置系数为 $a_i=(R_i-\bar R)/7$。全题组 MSE 总和除以 $W$ 后，同一公式中的 $t$ 和 $t^2$ 应替换成每次访问按 $a_i^2$ 加权的均值 $\bar t$ 与二阶矩 $u$。用仅凭逐回答均值可得的 $u_{\max}$ 代入。边界见[区间推导](weighted_tv.md)。若输出表的共同范数上限为 $L$，整体乘 $L^2$。不同位置的上限各异时，应把其平方放入权重，原有均值需重算。

## 4. 历史 A32 日志与载荷

采用 $M=151936$、$R=4096$。$A=0.002031200529$，$B=8.319797367248$，活跃率 $\pi=0.997727215733$，时间方差 $1-AB=0.983100823186$。分数表仅要求单位有界，取 $\|\mu_p\|\le1$。校准 96 题取 $\bar t=0.1508751827$、$u_{\max}=0.1503152459$。留出 192 题取 $\bar t=0.1569329465$、$u_{\max}=0.1563041246$。采用原规则 $\gamma=(1-\bar t_{\rm cal})/(1+\bar t_{\rm cal})=0.73780791355$，未用留出重选参数。此处使用旧留出资料作探索。

| 码长 | $K$ | 空余码字 | $\rho$ | $\nu$ | $\sigma_r^2$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 24 位 | 108 | 64,256 | 0.962461664888 | 0.926790290977 | 0.000457834598 |
| 32 位 | 28,266 | 40,448 | 0.999852880663 | 0.999705790185 | $7.2140\times10^{-9}$ |

| 码长 | 区域 | $\gamma=1$ | 校准 $\gamma$ | 校准 $\gamma$ 且 $\mu_p=0$ |
| --- | --- | ---: | ---: | ---: |
| 24 位 | 校准 | 0.466591 | 0.394162 | 0.393913 |
| 24 位 | 留出 | 0.483669 | **0.405709** | 0.405461 |
| 32 位 | 校准 | 0.450836 | 0.373330 | 0.373330 |
| 32 位 | 留出 | 0.468794 | **0.385444** | 0.385444 |

表中都是含回退后的保守上界。采用校准系数和一般单位表，留出每题平均 MSE 上限分别约 1.541679、1.464669。完整 409,229 个有效 token 的载荷为 1,227,687 或 1,636,916 字节。延迟至组末、只对 210,517 个混合组 token 访问时为 631,551 或 842,068 字节。24 位必须实际三字节打包才能实现所述字节数。32 位覆盖状态数已超过有符号 int32 的最大正值，编码和中间乘法建议使用 64 位整数，输出再按无符号 32 位表示。未使用的码字不传送额外信息。

纯编号可按 18 位连续打包，每个位置维持 32 位预算且必须逐位置整包时，两个最坏编号需要 36 位。跨位置可合包时，32 位预算允许每位置平均 $32/18$ 个编号，24 位允许 $24/18$ 个。因实际访问长度、可利用的 $a_i^2$、全错组跳过、编码协议、公共随机数和端到端性能不同，不能以一次固定 uint32 的 MC 上界直接宣布同价最优。另需比较完整行为重放、单纯公开噪声和允许同载荷压缩的基线。如何低成本获取每个访问的正确网络梯度是后续实测项。

## 5. 随机位有限时的附加误差

下述误差界区分随机源离散化和算术实现。假定 $M+1$ 个公开均匀量独立，各由 $b_0$ 位等概率中点产生。前 $M$ 个变量 $V_i$ 决定 $E_i=-\log(1-V_i)$，最后一个为 $U$。实数运算精确，最终同值由固定编号优先打破。保留连续模型的 $A,B,\rho$。令 $\Delta=2^{-b_0}$。定义

$$
\lambda=B+M\Delta,\quad m_*=[M(K+5)+2]\Delta,\quad
\eta_1=5m_*(4+B+\lambda),\qquad
\eta_2=10m_*[(4+B+\lambda)^2+\lambda].
$$

则单行期望偏差范数至多 $\eta_1$、单行 MSE 相对连续模型的绝对变化至多 $\eta_2$。固定组间权重，每个访问有独立网格随机源且每题最多 $8\times1024$ 次访问时，总 MSE 除以 $W$ 的增加至多 $\eta_2+8192\eta_1^2$。这是一条有意保守的绝对界。

**证明。** 依次用中点网格替换每个连续坐标。任一坐标的向量函数在中点平均和连续积分之间的范数差至多为网格宽度乘总变差，逐格积分并加总即可。设 $Z=Y-\mu_q$。换某个时钟坐标 $V_i$ 时，给定其余坐标（含 $U$），取 $N_{-i}=\sum_{j\ne i}\mathbf1_{\{E_j<Bp_j\}}$，$H=4+B+N_{-i}$。因活跃时 $C\le T\le B$，落选项的单位跳变次数计入 $N_{-i}+1$，正部线性项总和至多 $B$，所以沿整个坐标 $\|Z\|\le H$。各其余坐标无论使用连续还是网格分布，事件概率均至多 $Bp_j+\Delta$，因此 $E N_{-i}\le\lambda$、$\operatorname{Var}N_{-i}\le\lambda$。

- 变化 $V_i$ 时，$i$ 获胜的区间是左侧一段。此段内非活跃两端输出常量，活跃段至多 $K+1$ 个码字区间。固定码字时 $C$ 固定，只有赢家项随 $E_i$ 变化，两个组成系数都单调，每段变差至多 $1+B$。在 $i$ 落选的右侧，其他赢家与 $C$ 均固定，只有 $L_i$ 变化，至多再有一个阈值。合计不超过 $K+5$ 个内部有界变差的区间。每个界点允许独立取值，计入两次至多 $2H$ 的跳变。因此 $Z$ 的总变差不超过 $5(K+5)H$，平方范数的变差不超过 $10(K+5)H^2$。在区间两端用相应单侧极限定义函数，不改变任何中点或连续积分。
- 只变化 $U$ 时，$X,T$ 固定，$C$ 至多两段单调，每段所有阈值跳变量之和至多 $N=\sum_j\mathbf1_{\{E_j<Bp_j\}}$，其余连续项的变差至多 $1+B$。令 $H=4+B+N$，段间及端点取值落在同一范数界内，故可用 $10H$ 和 $20H^2$ 粗界两种变差。$N$ 满足同一均值和方差界。
- 以上中点误差逐坐标相加即得 $\eta_1,\eta_2$。每组跨位置的残差内积期望只由偏差产生，绝对贡献至多 $(\sum|a_i|)^2\eta_1^2$，对所有访问用 Cauchy 不等式给出 8,192 倍的统一常数。各位置若有不同精度和访问策略，应使用实际权重重算。

| 码长 | 每个均匀量位数 | 单行偏差上界 $\eta_1$ | 每组 MSE 增量除权重的上界 |
| --- | ---: | ---: | ---: |
| 24 | 53 | $1.9671\times 10^{-7}$ | $8.279\times10^{-6}$ |
| 32 | 53 | $4.9214\times 10^{-5}$ | $0.002092$ |
| 24 | 64 | $9.6049\times 10^{-11}$ | $4.043\times10^{-9}$ |
| 32 | 64 | $2.4030\times 10^{-8}$ | $1.012\times10^{-6}$ |

这里的位数指独立均匀源的有效位数，PRNG 的种子长度和容器数据类型均不能单独保证这种独立性。64 位中点含 65 位分母，转成 binary64 可能舍入到 1，直接取负对数可能得到无穷。53 位中点同样可能在区间顶端舍入至 1。用整数补数、较高精度和边界复核保持网格语义。若实际随机流共享部分信息、拒绝某些时钟、下溢、截断、使用其他网格或替换赢家采样算法，以上界需另行核对。

### 5.1 算术误差应独立处理

在同一网格上，对赢家比较、活跃区间、分箱和落选阈值采用可信上下区间，区间重叠处提升精度，真并列按冻结规则处理。若经核验每条路径输出向量相对该网格的实算值范数差至多 $\xi$，则每组误差的均方根再至多增加 $\xi\sum|a_i|$。整个归档的总 MSE 除以 $W$ 可取

$$
\left(\sqrt{U_{\rm packet}+\eta_2+8192\eta_1^2}+\sqrt{8192}\xi\right)^2.
$$

通过全系数误差的 $\ell_1$ 和、表范数界及梯度数值路径可以构造 $\xi$。对量化后的 BF16 反向，必须实测直接 VJP 和组合 VJP 差异。普通 FP32 floor 在分箱边界附近可能相差整档，因而不能直接把机器 epsilon 当作 $\xi$。此稿未对具体设备给出 $\xi$ 认证。

## 6. 数值复核入口

本目录运行下方 Python 3.11 代码。输入 [weighted_tv.json](weighted_tv.json) 的 SHA-256 为 `21d5a1d396358fb16cbeec407266702910d7aa1f37022170a99897cffb6564a8`。复算时逐项比较 50 与 85 位十进制算术，绝对差均小于 $10^{-44}$。同一组输入按 binary64 稳定写法计算的风险上界差小于 $2\times10^{-15}$。该比较校验历史摘要的代入值，未覆盖生产时钟、PRNG、整数打包或梯度的实际误差。

~~~python
import json, math
from decimal import Decimal as D, localcontext
from pathlib import Path

def receipt(digits):
    with localcontext() as context:
        context.prec=digits
        data=json.loads(Path('weighted_tv.json').read_bytes(),parse_float=D)
        V=151936
        R=D(4096)
        A=R.ln()/(R-1)
        B=A*R
        prob=(-A).exp()-(-B).exp()
        var=1-A*B
        out={}
        for bits in (24,32):
            k=(1<<bits)//V-2
            assert V*(k+2) <= (1<<bits) < V*(k+3)
            h=R.ln()/k
            rho=(1-(-h).exp())/h
            nu=(1-(-2*h).exp())/(2*h)
            noise=nu-rho*rho
            assert 0 < noise < nu
            for label in ('cal','hold'):
                row=data['summaries'][label]['pooled']
                t,u=row['tv_weighted'],row['tv2_max']
                for g in (D(1),data['calibration_gamma']):
                    unit=1-2*g*rho*(1-t)+g*g*(rho+var*nu*u+noise)
                    bound=1-prob*(1-unit)
                    centered=bound-prob*g*g*noise
                    name=f'{bits}/{label}/{g}'
                    out[name]=(bound,centered)
                    hf=float(h)
                    rf=-math.expm1(-hf)/hf
                    vf=-math.expm1(-2*hf)/(2*hf)
                    approx=1-float(prob)*(2*float(g)*rf*(1-float(t))-
                        float(g)**2*(rf+float(var*u)*vf+vf-rf*rf))
                    assert abs(approx-float(bound)) < 2e-15
            for b in (53,64):
                gap=D(2)**(-b)
                lam=B+V*gap
                size=(V*(k+5)+2)*gap
                bias=5*size*(4+B+lam)
                delta=10*size*((4+B+lam)**2+lam)
                out[f'{bits}/grid/{b}']=(bias,delta+8192*bias*bias)
        return out

lower=receipt(50)
higher=receipt(85)
for name, values in higher.items():
    assert all(abs(a-b)<D('1e-44') for a,b in zip(values,lower[name]))
    print(name,*(f'{v:.12g}' for v in values))
~~~
