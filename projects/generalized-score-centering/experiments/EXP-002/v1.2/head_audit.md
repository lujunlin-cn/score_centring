# 高概率动作与混合接口的独立核查

2026-12-16 · EXP-002 v1.2 · 基于 [heavy_head.md](heavy_head.md) 修订稿、[浓度程序](concentration.py)、[浓度表](concentration.json) 和 Windows 归档原件。核查范围为历史证据、可见头部下的统计定理与费用单位。

**结论。** 在原稿规定的每项 $10^{-8}$ 摘要误差条件下，阈值计数、平方概率和下界和固定规模的 $D_B$ 不等式均通过独立计算。对已知头部和固定正的内部质量，混合接口首项公式在声明的分散假设下通过数学核查。真实 Qwen 整行分布有相当多大原子，去掉头部后的分布和查询成本仍需实测。

## 1. 历史日志独立复算

在 D 盘归档逐题校验 SHA-256 后，使用与原稿不同的计算路径。三个种子各 32 道校准、64 道留出，共 288 道。混合题各 48 和 106 道，非零系数访问数 96,818 和 210,517。组权重使用整数 $|8R_i-\sum_j R_j|$ 及其平方，归一化时抵消相同常数。

- 对 binary64 归档量用整数比值转成 $10^{-36}$ 网格。以 $\delta=10^{-8}$ 放宽输入。用 $e^x\ge(1+x/2^{52})^{2^{52}}$ 构造指数下界，所有乘法和平方向下取整。基数在档案所有输入上为正。采中概率上限和每题平方残差预算向上取整。由此得到包含真实参数的放宽集合。
- 对每条回答先假定所有位置都满足“最大动作概率不超过阈值”，从额外能量消耗**最大**的约束依次移除，直至剩余约束可由预算支付。所需移除次数下界恰好对应原稿按代价升序最多保留的约束数。逐一检查两分布、七个阈值、三种权重、两分区及三种子和合并值，336 个比例在原稿向下截断七位后完全相符，112 个未加权绝对计数相符。
- 对平方概率和下界，采用带区间保护的 Newton 迭代只选择非负乘子 $\lambda$。评估阶段用固定网格整数重新计算 $\min_{0\le z\le c}\{w^2z^2+\lambda(1-z)^2\}$ 的确切分段公式。内点为 $\lambda w^2/(\lambda+w^2)$，边界为 $w^2 c^2+\lambda(1-c)^2$。正项逐个向下取整，预算扣除向上取整。由弱对偶性保证下界，乘子选择的浮点误差仅影响紧度。48 个下界均至少达到原稿报告值，向下截断七位后最大差为 $10^{-7}$。

| 区域 | 分布 | 覆盖位置 | 最大项 >0.1 | 最大项 >0.25 | 最大项 >0.5 | 等访问平方和下界 | 按 $\lvert a\rvert$ | 按 $a^2$ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 校准 | $p$ | 96,818 | 62,529 | 52,131 | 20,133 | 0.2840767 | 0.2971407 | 0.3076257 |
| 校准 | $q$ | 96,818 | 75,896 | 66,782 | 31,315 | 0.3498810 | 0.3556863 | 0.3601799 |
| 留出 | $p$ | 210,517 | 130,778 | **106,382** | 33,662 | 0.2606206 | **0.2738027** | 0.2840611 |
| 留出 | $q$ | 210,517 | 161,656 | 140,390 | 58,032 | 0.3313677 | 0.3370141 | 0.3413328 |

对任一 $B\ge0$ 和 $p_{hi}\in[0,1]$，有 $\min(1,(1+Br_h)p_{hi})\ge p_{hi}$。按完整行为行逐次访问、$r_h\propto |a_i|$ 得 [混合查询定理 6](hybrid_theory.md) 的 $D_B\ge0.2738027$。这个 $D_B$ 是跨全部留出访问、一次合并归一化后的数。逐题分配、按重复前缀合并、扣除已知头部或归一化尾部时须重算。当前样本不足以判定任意增长序列上的收敛性，也不能根据单个下界确定哪种估计器表现最好。

### 1.1 独立地给 TV 下界

暂时遮住已记录的逐回答 TV。记采中动作行为概率 $x_t=q_t(y_t)$，按单个对数比建立 $r_t^-\le p_t(y_t)/q_t(y_t)\le r_t^+$。$c_t=\min(1,1/r_t^-)$，$V$ 为[原稿](heavy_head.md)的放宽预算。则

$$
\mathrm{TV}(p_t,q_t)\ge |p_t(y_t)-q_t(y_t)|
\ge d_tx_t,\qquad d_t=\max\{0,r_t^--1,1-r_t^+\}.
$$

对每条回答和任意 $\lambda\ge0$，加上约束乘子得到

$$
\sum_t \mathrm{TV}(p_t,q_t)
\ge \sum_t \min_{0\le z\le c_t}
  \{d_tz+\lambda(1-z)^2\}-\lambda V .
$$

当 $\lambda>0$，最小点为 $1-d_t/(2\lambda)$ 在 $[0,c_t]$ 上的投影。实现以定点整数向下求值，将 $1/r_t^+$ 也写成指数下界以避免上溢。用归档 TV 逐条核对，全部不小于计算下界。以下下界向下取八位，小数末位受记录口径影响。

| 区域 | 活跃访问下界 / 均值 | 按 $\lvert a\rvert$ 下界 / 均值 | 按 $a^2$ 下界 / 均值 |
| --- | ---: | ---: | ---: |
| 校准 | 0.05982880 / 0.16929414 | 0.05546159 / 0.15882416 | 0.05210721 / 0.15087518 |
| 留出 | 0.06223089 / 0.17924545 | 0.05672982 / 0.16670386 | **0.05242364 / 0.15693295** |

实际平均值来自归档逐回答 TV，权重平方口径与 [weighted_tv.json](weighted_tv.json) 独立一致。未认证重新运行模型时 $10^{-8}$ 的误差容限，所有下界条件于历史摘要误差的假设。保留原始逐行概率后可更直接检验最大值、剩余原子质量和尾部比例。

## 2. 头部扩展

**条件。** 头部支持和两侧真实概率已知，$\alpha,\beta$ 分别为尾部的学习器和行为质量。尾部共同质量 $v'$ 满足 $v'\ge v>0$，未归一化差的上限 $m=\alpha-v>0,\ u=\beta-v>0$，各常数随预算固定。仅考虑严格正行为、统一 $\|s_i\|\le1$、分散条件 $B\max_{i\in L}p_i\to0$，收费类型固定且费用严格正，至少有一种赢家接口。若仅知整行 TV 上限 $x$，已知头部的正负差 $u_H,m_H$ 满足 $u_H-m_H=\alpha-\beta$，因此 $x-u_H+\alpha-\beta=x-m_H$，原稿的两个尾部限制一致。若可行集合强迫 $m$、$u$ 或 $v$ 恰为零，需重新考虑退化边界。

### 2.1 上界与有限预算检查

令 $n=n_J+n_P$、$h=(n_J-1)_+$、$d=mn+vh+n_E$，$c=mn/d$、$b=vh/d$、$f=n_E/d$。直接在尾部抽取赢家时，把 $n,h$ 同时除以 $\beta$ **再构造** $d,c,b,f$。对于每个尾部动作取 $a_i=\min(p_i,q_i)$。在整行抽样时，赢家函数以 0 处理头部命中，二阶矩在尾部满足

$$
q_i[1-(1-c)a_i/q_i]^2\le q_i-(1-c^2)a_i .
$$

时钟补偿给定所有赢家及赢者时间时无偏，因而与赢家函数正交。照常计入头部命中行的时间，未赢列仍然给出尾部信息。按名估计独立，用比值 $a_i/p_i\in[0,1]$ 的平方至多为其本身可得三项风险合计上界

$$
F(v')=\frac{\beta-v'+c^2v'}n+
\frac{b^2(\alpha-v')}h+
\frac{f^2[v^2+(\alpha-2v)v']}{n_E}.
$$

零分母项按相应权重 0 省略。直接展开得

$$
d^2F'(v')=-(2mv+v^2)h-\alpha n_E-
(vh+n_E)^2/n,\quad F(v)=u/n+vm/d .
$$

故 $v'=v$ 是保守上界取值处。直接尾抽时赢家项乘 $\beta$，方差界为原值乘 $\beta$。时钟对比阈值使用 $p_i/\beta$，给定获胜时间后的单侧补偿不要求这些阈值加和为 1。此时 $h$ 的有效值亦为 $h/\beta$。按名 E 仍返回原始质量，数据不改变。按有理数遍历 285 组 $(\alpha,\beta,v)$、两种调用口径和 60 组非退化次数，共 34,200 次验证，系数归一、上界恒等式和斜率全部相等。

### 2.2 下界信息坐标

固定严格内部的 $v_0$，$m_0=\alpha-v_0,u_0=\beta-v_0$。三类近等包的真实行为质量取 $z/(2L_0)$，$z\in\{l,\alpha,U\}$，$l\downarrow0$、$U\uparrow\infty$ 需放在预算极限之后。类别比例依次趋于 $m_0/\alpha,v_0/\alpha,0$，其中 $\pi_2 U\to u_0$。沿 $(-a,a-b/U,b/U)$，目标斜率趋于 $\alpha a+b$。用 [mixed_clocks.md §§3–5](mixed_clocks.md) 的条件 Hellinger 比较逐项核对。

- 对任意点名，普通未知包和被时钟排除高类的包，信息极限均为 $a^2(\alpha/m_0+\alpha/v_0)=\alpha^2 a^2/(m_0v_0)$。先条件于标记史再取两类上界，允许算法挑选已排除高类的包。
- 整行赢家的信息为 $\sum z_jd_j^2/\pi_j$，极限 $b^2/u_0+\alpha^2a^2/v_0$。头部行为质量在相邻参数中固定，相应直接信息为零。J 还观测尾部未赢时钟，低段标记贡献 $(\alpha-l)a^2/\pi_0\to\alpha^2a^2/m_0$，较高段贡献 $O(1/U)$。在先固定 $l,U$ 后增加预算，按原证明处置所有标记和截停，记号中 $o(1)$ 不要求对无界 $U$ 一致。
- 记 $L'=\alpha a$。三类调用的信息都可写为 $A_i b^2/u_0 + D_i(L')^2/(m_0v_0)$，对应的 $(A_i,D_i)$ 依次为 J 的 $(1,\alpha)$、P 的 $(1,m_0)$、E 的 $(0,1)$。直接尾部抽样时只给 J、P 的两个坐标同乘 $1/\beta$。这是按名动作单位不随归一变化的必要区别。
- 先按各自费用除坐标，取凸包内最小化 $u_0/A+m_0v_0/D$ 的 $(A_*,D_*)$。选 $b=u_0/A_*$、$L'=m_0v_0/D_*$。沿任意可选顶点的方向导数非负，故单位价最大信息为 $b+L'$。相邻目标斜率平方除以该信息，恰得 $b+L'$。令 $v_0$ 递减至 $v$，得到原稿公式。若有真实 top-k 上限，按固定 $U$ 下 $q_i=O(U p_i/\alpha)$ 核查排序，原稿给的 $\max_L p_i/q_{\min,H}\to0$ 足以保证每组固定参数的困难族合法。

端点核对为纯 P 整行首项 $\beta$、直接尾抽 $\beta^2$，纯 J 整行 $\beta-v^2/\alpha$、直接尾抽 $\beta(\beta-v^2/\alpha)$。代入 $\alpha=\beta=0.1$、$v=0.05$，纯 J 的两种系数为 0.075 和 0.0075。按次数稀释的后者若需拒绝抽样，平均每个有效样本花费 10 次尝试。省略未命中费用会虚增收益。头部选择若依赖真实 $q$，需单列查找与验证成本。原公式预设固定已知头部，允许其余质量自由变化，额外排名、共享模型约束和主动筛选时钟都可能改变下界。

## 3. 独立复核入口

审查时 [heavy_head.md](heavy_head.md)、[concentration.py](concentration.py)、[concentration.json](concentration.json) 的 SHA-256 依次如下。

~~~text
541491a23a66efa8d8c887e087c75a5397fb63b219ae225fa1470c541a6e394b
a3182410ebc6219df1e6a0a8f2342da171dabd11f9a0b60089dd64ce27c21fa9
03a4bcf840502780ba4c7d772969334636708bf73c1ef444e0af8a588763b8d1
~~~

本目录使用 Python 3.11 和 NumPy 运行下方脚本。默认读取 D 盘。若已在其他位置恢复 RUN-002，修改变量 d 指向其父目录。所有输入只读，原程序另以 `py -3.11 -B concentration.py --check` 对 Git 归档核对成功。

~~~python
from collections import defaultdict
from pathlib import Path
import hashlib, json, math
import numpy as np

M, scale = 151936, 10**36
delta = scale // 10**8
grid = (1, 5, 10, 25, 50, 75, 90)
d = Path("D:/Score_centring/exp002-v11")
ref = json.loads(Path("concentration.json").read_bytes())
manifest = Path("../v1.1/runs/RUN-002/verification/archive/hashes.json").read_bytes()
assert hashlib.sha256(manifest).hexdigest() == ref["manifest"]
catalog = {r["path"]: r["sha256"] for r in json.loads(manifest)["files"]}

def ceildiv(num, den):
    return -(-num // den)

def scaled(value, up):
    a, b = value.as_integer_ratio()
    return ceildiv(a*scale, b) if up else a*scale//b

def lower_ratio(log):
    # exp(x) >= (1+x/2**52)**(2**52), every multiplication rounds down.
    x = scaled(-log, False) - delta
    z = scale + (x >> 52)
    assert z > 0
    for _ in range(52):
        z = z*z//scale
    assert z > 0
    return z

def dual_multiplier(budget, ratios, caps):
    # Find a plausible multiplier with a safeguarded Newton iteration.
    n = len(caps)
    if budget >= n:
        return 0
    w2 = np.square(np.array(ratios,dtype=float) / float(scale))
    limit = np.asarray(caps,dtype=float) / float(scale)
    lo, hi, probe = 0., math.inf, 1.
    for _ in range(100):
        z = probe / (probe + w2)
        rem = 1 - np.minimum(limit, z)
        err = rem @ rem - budget
        if abs(err) < 1e-10:
            break
        if err > 0:
            lo = probe
        else:
            hi = probe
        slope = 2*np.sum((z < limit)*rem**2/(probe+w2))
        nxt = probe+err/slope if slope > 0 else math.inf
        if not lo < nxt < hi:
            nxt = (lo + hi)/2 if math.isfinite(hi) else 2*probe
        probe = nxt
    return scaled(float(probe), False)

def minimum_tv(c,rates,budget):
    cap = np.array(c,dtype=float)/float(scale)
    coeff = np.array(rates,dtype=float)/float(scale)
    left, right = 0., 1024.
    for _ in range(48):
        value = (left+right)/2
        deficit = np.minimum(1., np.maximum(1.-cap, coeff/(2*value)))
        if np.sum(deficit**2) > budget/scale:
            left = value
        else:
            right = value
    L = scaled(right,False)
    score = -ceildiv(L*budget,scale)
    for a,C in zip(rates,c):
        if a >= 2*L:
            score += L
        elif 2*L*C <= (2*L-a)*scale:
            score += (a*C*scale+L*(scale-C)**2)//scale**2
        else:
            score += a-ceildiv(a*a,4*L)
    return max(0,score)

def one(record):
    r = [lower_ratio(log) for log in record["log_ratios"]]
    n = len(r)
    c = [min(scale, ceildiv(scale**2, x)) for x in r]
    used = [(scale-x)**2 for x in c]
    budget = ceildiv((scaled(record["proxy"], True)+n*delta)*(M-1), M)
    room = budget*scale - sum(used)
    assert room >= 0
    rhi_inverse = [lower_ratio(-log) for log in record["log_ratios"]]
    rates = [max(0, x-scale, scale-ceildiv(scale**2,y))
             for x,y in zip(r,rhi_inverse)]
    tv = minimum_tv(c,rates,budget)
    assert tv <= scaled(record["tv_qp"],False)*n
    for law, ratio in (("q", [scale]*n), ("p", r)):
        counts = []
        for pct in grid:
            extra = []
            for x, top, cost in zip(ratio, c, used):
                cap = min(top, ceildiv(pct*scale**2, 100*x))
                extra.append((scale-cap)**2 - cost)
            spending = sum(extra)
            large = 0
            for charge in sorted(extra, reverse=True):
                if spending <= room:
                    break
                spending -= charge
                large += 1
            counts.append(large)
        L = dual_multiplier(budget / scale, ratio, c)
        score = -ceildiv(L*budget, scale)
        for x, top in zip(ratio, c):
            den = x*x + L*scale
            if top*den >= L*scale**2:
                score += L*x*x // den
            else:
                score += (x*x*top*top + L*scale*(scale-top)**2)//scale**3
        yield law, [n,max(0,score),*counts,tv,scaled(record["tv_qp"],False)*n]

totals = defaultdict(lambda:[0]*11)
for split, size in (("cal",32),("hold",64)):
    for seed in (2026121401,2026121402,2026121403):
        for idx in range(size):
            name = f"RUN-002/seeds/{seed}/diagnostics/{split}/row_{idx:03d}.json"
            payload = (d/name).read_bytes()
            assert hashlib.sha256(payload).hexdigest() == catalog[name]
            row = json.loads(payload)["data"]
            assert row["binding"]["seed"] == seed and row["binding"]["label"] == split
            for rew, traj in zip(row["rewards"],row["trajectories"],strict=True):
                a = abs(8*rew - sum(row["rewards"]))
                if a == 0:
                    continue
                for law,vals in one(traj):
                    for kind,mul in (("active",1),("abs",a),("squared",a*a)):
                        for which in (str(seed),"pooled"):
                            store = totals[(split,which,kind,law)]
                            for i,value in enumerate(vals):
                                store[i] += mul*value

comparisons = []
for k,values in sorted(totals.items()):
    split,seed,kind,law = k
    expected = ref["splits"][split][seed][kind][law]
    den, lower, *counts, tv, observed = values
    result = (10**7 * lower)//(scale * den)
    assert result >= round(10**7*expected["mean_sum_prob_squared_lower"]),k
    if kind == "active":
        assert counts == expected["guaranteed_counts"], (k,counts,expected)
    reported = [round(t*10**7) for t in expected["fraction_max_strictly_above_lower"]]
    guaranteed = [10**7 * c // den for c in counts]
    assert guaranteed == reported,(k,guaranteed,reported)
    comparisons.append(result - round(10**7 * expected["mean_sum_prob_squared_lower"]))
    if seed=="pooled" or (kind=="squared" and split=="hold" and law=="p"):
        print(k,den,result,counts,10**8*tv//(scale*den),observed/(scale*den))
print("comparisons",len(comparisons),min(comparisons),max(comparisons))

from fractions import Fraction as F
from itertools import product
count=0
for A,B,W in product(range(1,11),repeat=3):
    if W>=min(A,B):continue
    a,b,v=F(A,10),F(B,10),F(W,10)
    m,u=a-v,b-v
    for q in (1,b):
        for nj,np_,ne in product(range(4),repeat=3):
            if nj+np_==0:continue
            n=F(nj+np_)/q
            h=F(max(0,nj-1))/q
            d=m*n+v*h+ne
            c,j,e=m*n/d,v*h/d,ne/d
            assert c+j+e==1
            def upper(x):
                work=(b-x+c*c*x)/n
                if h:work+=j*j*(a-x)/h
                if ne:work+=e*e*(v*v+(a-2*v)*x)/ne
                return work
            assert upper(v)==u/n+v*m/d
            assert upper(min(a,b))<=upper(v)
            assert (upper(min(a,b))-upper(v))*d*d/(min(a,b)-v)==-(2*m*v+v*v)*h-a*ne-(v*h+ne)**2/n
            count+=1
print("rational identities",count)
~~~
