# 混合查询全局预算定理的独立数学复核

2026-12-16 · EXP-002 v1.2 · GPT-6 Codex 交叉审查

**结论。** [hybrid_theory.md](hybrid_theory.md) §6 的定理 5、6 在修订后条件下通过本轮数学复核。主结果是问题族极小极大风险的一阶常数。固定快照上的收益仍需另测。原稿有两处外推风险，已请作者修正并查验修改。此处核查 §1–2、§6 和相关的 §8.1–8.2 证明依赖。未独立认定技术首创性，也未对其余各节出具全面审查。

## 1. 修正与反例

1. **离散高斯的后验斜率。** §6.2 后半句现已要求 $s\to\infty$ 且 $(t-L)/s,(U-t)/s\to+\infty$。只要求远离两端仍有反例。取 $b\equiv1,s=1,t=0$ 和区间 $[-m,m]$。令 $m\to\infty$，斜率趋于离散高斯的方差。由高斯函数的 Fourier 级数
$$
Z(t)=\sum_{x\in\mathbb Z}e^{-(x-t)^2/2}
=\sqrt{2\pi}\sum_{k\in\mathbb Z} e^{-2\pi^2k^2}\cos(2\pi kt)
$$
可见 $Z'(0)=0,Z''(0)<0$。所以 $f'(0)=1+Z''(0)/Z(0)<1$，即使误差很小，固定尺度的极限也不等于 1。§6.3 的构造本身符合完整条件。
2. **不同成本类别。** §6.4 末段现已明确按照各类或各节点独立施加约束。只有一个跨类总 TV 半径时不能把同一个半径分别代入各类常数。举例令两类归一权重各 $1/2$，同类 PR/EVAL 价格相同，但类 1 成本为 1，类 2 成本为 100。跨类 TV 加权平均至多 $1/8$。直接按每类 $1/8$ 计算为 $(11/2)^2 F(1/8)=847/64$。固定类 1 的 $q=p$，类 2 的 TV 可取 $1/4$。在满足分散条件的类 2 内，单独一类已有首项下界 $100 F(1/4)/4=75/4>847/64$。定理 6 正文的同成本、同约束结论允许仅有加权 TV。

## 2. 常数与证明链

**单节点常数。** 令 $w=1-\lambda+\lambda z$，内部三点律为 $\pi$。有 $E_\pi w=1$ 和 $E_\pi(z-1)=0$，且
$$
z-\gamma=(1-\gamma)w+(1-\lambda+\lambda\gamma)(z-1).
$$
故 $E_\pi (z-\gamma)^2/w=(1-\gamma)^2+(1-\lambda+\lambda\gamma)^2D$，其中 $D=E_\pi(z-1)^2/w$。极小点为 $\gamma=1-\lambda D/(1+\lambda^2D)$，最小值为 $V=D/(1+\lambda^2D)$，对应式 (1)、(5)、(7)。当 $a=\lambda=1$，以 $\gamma=0$ 直接处理。$b=\infty$ 的结论按内部有限上限逼近。$a=1,b=\infty,c_R=c_E=1$ 时对 $\lambda(1-(1-\varepsilon)\lambda)$ 求最大值，确得 $F(\varepsilon)$。

**相邻参数对的等号方向。** 在 $\sum d_j=0$ 上，$A=\sum z_jd_j$，$I_\lambda=\sum w_jd_j^2/\pi_j$。由带权 Cauchy–Schwarz，对任一 $\gamma$ 有 $A^2\le I_\lambda E_\pi[(z-\gamma)^2/w]$。取极小点及 $d_j=\pi_j(z_j-\gamma)/w_j$ 同时得 $A=I_\lambda=V$。在最优 $\lambda_0$ 处，
$$
(\bar c V)'=c_R I_E-c_E I_R.
$$
故端点或内点均有 $\max(I_R/c_R,I_E/c_E)=V/\bar c$。方向缩放到单位最坏信息成本后，目标斜率正好为 $\sqrt{\bar c V}$。若需整数，先固定严格内部参数和方向逼近精度，再作有理近似并用共同整数放大。最后依次取预算极限、逼近精度极限、约束边界极限。改变次序会失去所有包类别计数远大于使用量的一致保证。

**随机置换与固定个数的节点。** 令每个符号池含 $M$ 个包。给定历史后，已知包的 PR 似然仅含它自己的质量，未知包仍然在各池内均匀置换。每个新包的两相邻世界条件概率差分别为 $\pm z_jd_j/(2M)$（PR 新类别事件）或 $\pm d_j/(M-r_\sigma)$（点名）。$N=o(M)$ 时，对相邻策略所有可能触达的历史，类别计数未耗尽，所以两世界支撑相同。似然比平方的条件均值逐步乘 $1+\chi^2$，归一后非负超鞅给出式 (8)。随机或提前停止的策略受逐路径成本控制。相邻均值差受最坏 RMSE 与 $\sqrt{\chi^2}$ 的乘积控制，端点偏差至多两倍 RMSE，跨 $2T$ 个相邻参数取和后其相对贡献为 $O(M/(T\sqrt N))=o(1)$。固定节点使用同一目标方向和参数，故等号常数为 $(\sum|\omega_h|\sqrt{C_h})^2$。在全律按固定概率 $\rho_h>0$ 命中未知集合的版本中，命中独立于未知参数，PR 信息按 $\rho_h$ 线性缩小，调用成本须使用 $c_{R,h}/\rho_h$。

## 3. 无限增长节点数的下界

设每个有限预算对应有限节点，$p_{hi}$ 正且可见，辅助 PR 可在该节点直接条件采样，EVAL 可指定动作。重放整行、共享采样随机数、额外查询输出头或约束类之间的参数联动都会改变这个模型。

- **删大原子。** 写 $K_h=1+B r_h,\delta=D_B^{1/4}$。不满足 $K_h p_{hi}\le\delta$ 的加权总质量至多 $D_B/\delta=\delta^3$，舍去超限质量大于 $\delta$ 的整节点，至多损失 $\delta^2$ 权重。剩余各节点最大保留原子经归一化至多 $\delta/[(1-\delta)K_h]$，乘 $2M_h$ 后为 $O(\delta^{1/4})$，足以构造非空近等质量包。
- **局部尺度。** $M_h\asymp K_h\delta^{-3/4}$，$T_h\asymp K_h\delta^{-1/2}$，$\sigma_h^2=\delta^{1/4}/K_h$，于是 $s_h=M_h\sigma_h\gtrsim \sqrt{K_h}\delta^{-5/8}$，$T_h/M_h=O(\delta^{1/4})$。$u_B/\sigma_h\ge\delta^{-1/16}$，因此整数支持的两侧边界对 $\theta\in[-u_B,u_B]$ 都以至少这个量级远离中心。取整误差至多 $1/s_h$。
- **离散后验。** 在连续整数区间上给定任意正对数凹 $b(x)$，跨一步的密度比 $P_{t+1}(x)/P_t(x-1)$ 随 $x$ 非增，且边缘额外质量方向正确，故 $0\le f(t+1)-f(t)\le1$。该条件不直接蕴含 $f'(t)\le1$。从指数倾斜的矩母函数得 $\log E e^{y(X-EX)}\le s^2y^2/2+|y|$。积分尾界给 $E|X-EX|^3=O(s^3)$，再由 $f''=E[(X-EX)^3]/s^4$，才可把斜率控制为 $1+O(s^{-1})$。当先验 $b\equiv1$ 时，用网格宽 $1/s_h$ 的高斯矩黎曼和与两侧尾界得到 $1+o(1)$ 的双向结论。所有界与节点数独立。
- **自适应历史。** 即使策略依赖此前所有回复，各节点的条件似然在固定 $\theta$ 时仍分解。给定一个新命中的类别，局部似然乘 $M_h\pi_j\pm X_hd_j-r_{\pm j}$，另有与 $X_h$ 无关的常数。$T_h=o(M_h)$ 且所有 $\pi_j$ 固定为正，保证整个截断支持上因子为正。因子的对数二阶导非正，乘积对数凹。离散斜率引理因此可用于后验。若 $m_h=E[X_h\mid\theta,\mathcal D]$，则 $m_h'=M_h\operatorname{Var}(X_h\mid\theta,\mathcal D)/s_h^2$。PR 的新类别概率为 $\alpha_h z_j(M_h\pi_j\pm m_hd_j-r_{\pm j})/(2M_h)$，两符号池给出每次条件 Fisher 信息至多 $(1+o(1))\alpha_h I_R$。对指定符号池的 EVAL，分母 $M_h-r_\sigma$，得 $(1+o(1))I_E$。公开 $X_h$ 后该节点对 $\theta$ 的增量信息为零。
- **公开预算。** 每到 $T_h$ 次才赠送一次 $X_h$，该次新增条件信息至多 $(1+o(1))/\sigma_h^2\le(1+o(1))\delta^{1/4}T_h$。只对确实赠送的节点求和，逐路径有 $\sum T_h\le B/c_{\min}$。故额外信息 $o(B)$。顺序得分增量是鞅差，跨步交叉项消失。
- **将随机目标转回原风险。** 目标除以 $W$ 后，对公共参数的均值导数为 $A(1+o(1))$，其条件方差至多 $C A^2\delta^{1/4}\sum r_h^2/(1+B r_h)\le C A^2\delta^{1/4}/B$。先验余弦平方密度归一，Fisher 信息 $\pi^2/u_B^2\le\pi^2 B^{1/2}=o(B)$。先验积分分部下界适用于估计 $g(\theta)$。由 $\|Y-G\|_2\ge\|Y-g\|_2-\|G-g\|_2$ 及后一项 $o(B^{-1/2})$ 得原目标下界。构造全局混合先验中的每个行为表都在第一次调用前确定。极小极大下界取该先验平均即可，允许有偏和集中查询。

上界按 $r_h$ 随机选择前缀，使用联合表的混合估计，精确可观测的联合质量为 $r_hq_{hi}$。这种随机选点保证逐固定日志的期望正确，不能再条件于实际访问过的节点集合声称无偏。若 $D_B$ 未趋于零，公式的上界与有限预算方差证书仍有作用，尖锐首项的下界需另证。

## 4. 先导适应性依赖与实际适用范围

§8.1 先导样本用相同概率选择 PR 与 EVAL，得到 $(1+z)\Pi/2$。截断成本份额区间后，经验目标有界于 $2c_{\max}/\eta$，网格误差阶为 $O(c_{\max}\eta)$，并集界后最大抽样偏差期望阶为 $O(c_{\max}\eta^{-1}\sqrt{\log(1/\eta)/r})$。代入 $r\asymp B^{2/3},\eta=B^{-1/6}$，可得给定的加性余项。报价按 $rc_{\max}$ 预留，故预算逐实现满足。正式回复独立于先导，条件无偏成立。§8.2 的下界使用固定有限类别的内部离散近似。正的矩上限、$f(1)=0$ 与凸性共同允许向比值 1 收缩留出余量。下界适用于这些固定约束，不能直接推广至预算变化的紧约束或额外的已知模型结构。

对真实 Qwen，建议额外报告按本法的 $D_B$、实际归一化尾质量、$q/p$ 表支持、独立 PR 或同版点名能否取得精确概率。以旧轨迹 TV 直接代入大支持公式会混淆联合设计权重与逐 token 平均。独立公共时钟的 [共享方案](trial_design.md) 允许观察采样随机性，超出本定理下界的访问模型。

## 5. 独立有限复核

下段用 Python 3.11 标准库精确枚举 81 个新类别历史、3 个位置和 3 类下一次查询。取未归一化后验 $b(x)(9/10)^{(x-t)^2}$，以指数倾斜自然参数求导，分别从逐个后验状态求和与预测仿射式两条路径复查概率和斜率。共 729 项，概率和为 1，得分增量期望为 0，计算结果一致。标准化条件信息相对极限主项的最大修正比为 1.5026659839。这说明有限包时的修正因子不能省去。该值对应有限历史，随 $T/M$ 和局部扰动同时消失才可用渐近常数。

~~~python
from fractions import Fraction as F
from itertools import product
from math import prod

def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))

M = 40
z = (F(1, 2), F(1), F(3, 2))
pi = (F(1, 4), F(1, 2), F(1, 4))
d = (-1, 0, 1)
grid = range(-6, 7)
count = 0
peak = F(0)
for hits in product(range(3), repeat=4):
    records = {(sign, j): hits[2*r+k] for r, sign in enumerate([-1, 1])
               for k, j in enumerate([0, 2])}

    def posterior(t):
        weights = []
        for x in grid:
            factors = [M*pi[j]+sign*x*d[j]-i
                       for (sign, j), n in records.items() for i in range(n)]
            weights.append(F(9, 10)**((x-t)**2) * prod(factors))
        return [v / sum(weights) for v in weights]

    for t in (-2, 0, 2):
        law = posterior(t)
        mean = dot(grid, law)
        var = dot([(x-mean)**2 for x in grid], law)
        assert 0 <= dot(grid, posterior(t+1)) - mean <= 1
        for query in ("PR", -1, 1):
            sides = (-1, 1) if query == "PR" else [query]
            total = score = info = F(0)
            if query == "PR":
                total = sum(z[j]*n/(2*M) for (_, j), n in records.items())
            for side in sides:
                used = sum(n for (s, _), n in records.items() if s == side)
                for j in range(3):
                    c = z[j]/(2*M) if query == "PR" else F(1, M-used)
                    a = M*pi[j] - records.get((side,j),0)
                    b = side*d[j]
                    likelihood = [c*(a+b*x) for x in grid]
                    prob = dot(law, likelihood)
                    deriv = dot(law, [(x-mean)*v for x,v in zip(grid,likelihood)])
                    assert prob == c*(a+b*mean) and deriv == c*b*var
                    total += prob
                    score += deriv
                    info += deriv**2 / prob
            assert total == 1 and score == 0
            baseline = sum((z[j] if query == "PR" else 1)*d[j]**2/pi[j] for j in range(3))
            peak = max(peak, info*M**2 / (var**2*baseline))
            count += 1
print(count, round(float(peak), 10))
~~~

输出为 `729 1.5026659839`。另见[作者有限核对](hybrid_verify.py)。复核采用 LF 归一后的文本，自对应二级标题起至下一指定二级标题之前。§1 至 §3 之前的 SHA-256 为 `c1f867fc0ca95bdf696682db5305b47692146ae116168b773533de67462cb866`，§6 至 §7 之前为 `b5100619bcf835df6e13850faf3e02bd381a043454d4e5b81d5a48f7ff577385`。
