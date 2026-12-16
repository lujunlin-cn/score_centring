# 共享随机数方案的独立数学与预算复核

2026-12-16 · EXP-002 v1.2 · Codex 分工复核，19:25 北京时间复核增补稿。范围为固定日志下的解析式、有限例与候选验证设计。正式实施、冻结、真机结果和原创性各有独立检查环节。

**判定。** [试验草稿](trial_design.md) §1–3 的联合核、风险展开、谱判据、反例及辅助测量原理在声明的连续时钟和访问条件下成立。建议保留 0.6B A32 冻结快照的配对验证，主结果解释为固定题组恢复误差。六卡五向量预算覆盖主对照，完整同成本比较需要增加向量和端到端计时。给定真实分数表的收益方向需要实测。单一单位系数对任意分数表均改善的承诺已被既有 A32 日志排除。[历史反证与范围](archive_access.md#43-任意耦合的统一判据与真实行为日志中的反证)

## 一、数学复核

**联合概率。** 对 $i\ne j$，取原始指数变量 $E_i=x,E_j=rx$，雅可比为 $x$。同时赢要求 $q_j/q_i<r<p_j/p_i$。区间为空时概率零，其他指数变量须满足 $E_k>x\max(q_k/q_i,rp_k/p_j)$。积分掉 $x$ 后得

$$
K_{ij}=\int_{q_j/q_i}^{p_j/p_i}
\frac{dr}{(\sum_k\max(q_k/q_i,rp_k/p_j))^2}.
$$

切点为 $r=q_kp_j/(q_ip_k)$，每个线性段积分等于段宽除以两个端点高度的乘积。代换 $t=p_j/(q_i r)$ 即还原草稿的排序核。对角单独计算为 $(\sum_k\max(q_k/q_i,p_k/p_i))^{-1}$。上述积分可在原动作顺序直接验证，避开复用前缀扫描公式。

**单位系数上界。** 对称边权的第二项源于扣掉均值差的平方，符号是正号，因为 $\sum_i(q_i-p_i)=0$。当 $x<1<t$，利用 $H(u)\le1+u$ 得分子 $(xt)^2-xt+1-x^2$。$x\le1/2$ 时至少 $3/4-x^2$，$x>1/2$ 时利用 $z^2-z$ 在 $z>1/2$ 单调得至少 $1-x$。其余象限两项分别非负。分段凸性、折点导数、端点行和及最大最小坐标差的特征值估计均相符。二动作例的比值为 $4\delta(1-\delta)$，能够逼近给定常数。这个判据依赖整个概率表，极端小行为概率处可能失去判别力。

**谱判据。** 令 $A=(t-1)B_q+\beta(K+K^\top-qp^\top-pq^\top)-\beta^2 B_p$。有 $A\mathbf1=0$，标量二次型为 $tV_q-R_\beta$。任意非常数向量减去末坐标乘 $\mathbf1$ 都可唯一表示为末坐标零的向量。因此删去 $A$ 的最后一行和最后一列后严格正定，当且仅当任意非常数表均满足严格风险上界。这一判别与草稿加 $pp^\top$ 的做法等价，向量表只需逐坐标求和。$i<j$ 时外积生成元展开的各项分别为 $(1-t)q_iq_j$、$\beta q_i p_j(F_j-F_i-1)$、$-\beta p_i q_j$、$(1+\beta^2)p_i p_j$。对角和消元递推无误。等号落在非严格一侧，运行时接近零的主元需要高精度复核。

**反例。** 六动作两表在独立联合核下的 $(\mu_q,\mu_p,V_q,V_p)$ 均为 $(1/6,0,107/576,83/576)$。两种协方差为 $31/576$ 与 $61/576$，故单位控制的风险相对 MC 为 $128/107$ 与 $68/107$。小 TV 例按边缘相减得 $K_{13}=x-y-zd/(1+d)=2xd/(1+d)$。代入 $2d^3-K_{13}+d^2$ 即 $d^2(3d-1)/(1+d)<0$。改变表后 $z/(1+d)-z^2>0$。据此任何固定的非零实系数都可能在某一张表上使风险上升。前提是限定此共享时钟耦合，允许另选耦合的情形见[单对动作的区别](archive_access.md)。

**独立复算。** 原 [trial_budget.py](trial_budget.py) 的输出和 [trial_budget.json](trial_budget.json) 逐字段一致，重现 4,520 个原检查。另按上述 $r$ 积分和删除末坐标的有理数主子式检验，在分母 7、维数 2、3、4、5 的全部严格正有理分布对上逐一核对。886 对全部联合概率一致，取 $\beta\in\{-1,1/2,1,3/2\}$ 与 $t\in\{0,1/3,1,2\}$，14,176 次严格判定中 3,125 次成立、11,051 次不成立，均与三阶生成元判别一致。判定参考可将每个待测有理对称矩阵乘以所有分母的最小公倍数，应用 Bareiss 无主元消元，遇非正主元立即判严格正定失败。有限例提供实现交叉检查，任意维结论依赖解析推导。

## 二、测量和主张边界

1. 固定主日志、按访问分别独立取辅助动作，系数为 $a_i$。若跨回答合并同前缀，则对完全相同的概率行和梯度图只抽一套辅助动作，系数改用 $A_h$。两者代价分别按 $\sum_{i\in I_h} a_i^2$ 和 $A_h^2$ 加总。共用随机流和合并前缀不能在同一风险表中混用。
2. 对 $e_j=U_j-G$、$C_j=\sum_h A_h(\mu_p-\bar s_Y)$，有 $T_j-G=e_j-\beta C_j$。用 $5\times5$ Gram 可精确计算两份副本的误差平方均值、差分方差和交叉偏差平方估计。二者独立且同分布时交叉项的期望为偏差平方。辅助编码、归一化和审计参考出现共同系统误差时，比较只相对该参考有效。工程题应核对同一 $p=q$ 和同一随机键时 $U_j-C_j=G$、零组、极低概率、相同奖励、左右反向顺序、宽度 2 及跨设备聚合。测得偏差平方估计可为负；截断归零会引入偏差。
3. 线性输出与绑定词表下，未出现在输入中的词表行给出正确的逐节点方差下界。输入需包含完整提示词和有效前缀历史。排除输出权重另作非局部操作、分词表遮罩、权重重复计数等实现差异后才可使用。若用整题共同未见行的解析期望替换观测平方项，期望保持，方差能否下降取决于该项与余项的协方差。建议将原始全参误差设为主量。
4. 固定 $p,q$ 且已知 $p_i/q_i>2$ 时，分数表取动作指标可令任何耦合的单位系数超额风险为正。归档里 106/106 混合留出组有单例有效节点的采中比值大于 5。由此应把 $g>0$ 作为关于实际 Qwen 分数几何的可证伪预测。两条反向反例及真实日志未单独识别该预测的符号。恢复固定 SC 更新也不能推出同样比例的学习曲线提高。
5. 当前 $p$ 侧和 $q$ 侧各需完整词表，在新鲜辅助共享随机数下可实现该候选。只有旧轨迹和已有动作概率的静态离线日志缺少此接口。应同时报两侧词表读取、随机数生成、设备同步与有效载荷。词表 151,936 项可用 18 位编号，同一 32 位载荷还可留 14 位给量化信息。若结论限标准 uint32 ID 接口，可直接声明；若主张同字节最优，还须比较压缩实现及量化误差。

## 三、题表和功效

核查 [作者归档](../v0.5/logs/dataset.tar.gz) SHA-256 为 `1b791b01354a46555606d80691b75d6fc96fa0b3d009c9b4623268d73db740c0`，与 [历史拆分脚本](../v1.1/check_split.py) 一致。按零基左闭右开确定候选题号，沿用紧凑 UTF-8 JSON 数组的 SHA-256；先由排序数字与 target 重建全部作者语义 ID。候选两区各自数字多重集互异，彼此以及与旧测试 [0,416)、作者全训练、工程、奖励、筛选和消融分区的语义 ID 与数字多重集交集均为零。上述核查覆盖记录分区，历史其他任务的隐藏访问仍需在冻结时核对。

| 用途 | 题区 | 按种子尾号 01、02、03 分配 | 顺序语义 ID 摘要 |
| --- | --- | --- | --- |
| 校准 | [416,440) | [416,424)、[424,432)、[432,440) | `b6df575e72a888ec92155534435d3513c1703aeda32459cd712a9b8a05f56620` |
| 确认 | [448,544) | [448,480)、[480,512)、[512,544) | `419942e038a0de85aa3493a7718485446f08f30076bb594e48f281cfef84c763` |

共 120 题和 960 条主回答。[440,448) 处于本草案保留区。若仅将各题混合与否近似成独立 Bernoulli，沿用历史留出混合率 $106/192$，每种子 32 题中混合不足 8 的概率约 0.0127%。按旧最少混合种子 $28/64$ 计算约 0.861%，若降至 0.30 则达 21.18%。这些数值只评估最低题量，不表示检出 5% 效应的功效。

令 $A$ 为每题基线 MSE，$B$ 为每题候选 MSE，$g=1-EB/EA$。在题内配对、三层等样本、固定快照的渐近线性化中，令 $\sigma$ 为 $[(1-g)A-B]/EA$ 在种子内方差等权平均后开方。以 96 道确认题和双侧 95% 区间下端大于 0.05 为标准，若忽略删一和逐种子门槛，约 80% 功效所需真实效应约 $0.05+(1.96+0.842)\sigma/\sqrt{96}$。当 $\sigma=0.25,0.5,1$ 时为 12.15%、19.30%、33.59%。真实 $\sigma$ 尚缺估计，推荐预先固定样本和未决区，避免看确认集后改变题量。主结果应明确按混合数门槛检验每个种子，分母无效的重抽单列，保持 5,000 次题内配对索引摘要。若主量改为拟合的 $\widehat\beta$，预先约定条件于校准系数，或对独立校准区同步重抽并重新拟合，两者区间针对的随机性不同。

## 四、应计成本及决策

按 [旧六卡实测](trial_budget.json) 的混合率、时间分项及草稿公式独立换算。每种子 40 题，假设 VJP 可在两卡上均分，预算按三对并发的墙钟小时表示。

| 整组 VJP 数 | 覆盖 | 用全部题混合率，均值 / 分项 P90 | 历史最高种子混合率，均值 / 分项 P90 |
| ---: | --- | ---: | ---: |
| 5 | L0 与共享时钟及同 X 的 MC 两份副本 | 3.19 / 4.19 | 3.48 / 4.57 |
| 7 | 另存两份 CDF 候选误差向量 | 4.22 / 5.54 | 4.61 / 6.06 |
| 9 | CDF 同一 X 的 MC 也存两份 | 5.25 / 6.90 | 5.75 / 7.56 |

五向量不含其他强对照的全参误差测量。若另保存独立普通向量、top-k 基线、多档样本、工程重放或端到端计时，按实际实现额外计费。单位系数的 CDF 对照若只评价全参 MSE，可以直接反向两份误差向量，合计七次。原 §5.3 全混合、八向量且取分项 P90 时约 10.815 小时，末位舍入差异对判断无影响。三对并发的真正瓶颈是最慢一对，三对同步屏障还会增加开销。反向耗时二分、固定 Gram 时间和配对调度均为外推条件。输入搬运、资格检查、辅助抽样、调度恢复以及推理与训练可能共用资源的耗时只能由真机确认。

历史 A32 三份文件记录共 7,152,897,273 字节，归档存在，旧恢复路径检查全链，需独立只读载入和 BF16 参数摘要核对。1.7B 的六卡恢复与普通 Gram [工程检验](../../EXP-003/engineering/ascend-pair/runs/20261216/report.md) 不能替代新接口验收。先有研究者对实际候选、题表、预算和停机条件的选择，再将工程题的容差、数值失效规则、主辅流相互隔离及断点重放写入执行冻结。当前意见支持进入该决策点。

## 五、审查版本与有限复核入口

本次核查的草稿与脚本按 LF 文件字节的 SHA-256 记录如下。若原稿继续修订，变更部分单独核对。

- [trial_design.md](trial_design.md) `4ae51b781758a76b0298c8781426951ca9d1a94519486aa7712ead730b3bf5e2`。增补稿纳入动作比值反证、量化基线和三对并发的慢组预算。
- [trial_budget.py](trial_budget.py) `b318eb69cf6c56980caa16fab82d87123219a00587bfdd1b83a43a45e64b31a6`
- [trial_budget.json](trial_budget.json) `1c7ad858fcce83061f7343db5a4aec42111c75d480252963bdf301bbadcef619`

在本目录把以下 Python 代码送入 Python 3.11，使用原检查器的分布枚举和受检函数，独立构造联合概率与判号。计算中只使用有理数。

~~~python
from fractions import Fraction as F
from itertools import product
from trial_budget import compositions, race, dense_kernel, structured_check

def integrate(q,p,i,j):
    if i==j:
        return 1/sum(max(x/q[i],y/p[i]) for x,y in zip(q,p))
    l,u=q[j]/q[i],p[j]/p[i]
    if l>=u: return F(0)
    points={l,u}
    for x,y in zip(q,p):
        b=x*p[j]/(q[i]*y)
        if l<b<u: points.add(b)
    grid=sorted(points)
    height=lambda r:sum(max(x/q[i],r*y/p[j]) for x,y in zip(q,p))
    h=list(map(height,grid))
    return sum((b-a)/(s*t) for a,b,s,t in zip(grid,grid[1:],h,h[1:]))

def pd(h):
    a=[[int(x) for x in row] for row in h]
    previous=1
    for k in range(len(a)):
        if a[k][k]<=0: return False
        for i in range(k+1,len(a)):
            for j in range(k+1,len(a)):
                d=a[k][k]*a[i][j]-a[i][k]*a[k][j]
                assert d%previous==0
                a[i][j]=d//previous
        previous=a[k][k]
    return True

def sign(q,p,K,b,t):
    from math import lcm
    A=[[ (t-1)*((i==j)*x-x*z) -b*b*((i==j)*y-y*w) +b*(K[i][j]+K[j][i]-x*w-y*z)
        for j,(z,w) in enumerate(zip(q,p))] for i,(x,y) in enumerate(zip(q,p))]
    B=[row[:-1] for row in A[:-1]]
    den=lcm(*(v.denominator for row in B for v in row))
    return pd([[v*den for v in row] for row in B])

pairs=checks=passed=0
for k in range(2,6):
    for q0,p0 in product(compositions(7,k),repeat=2):
        order=sorted(range(k),key=lambda i:p0[i]/q0[i])
        q,p=([a[i] for i in order] for a in (q0,p0))
        K=[[integrate(q,p,i,j) for j in range(k)] for i in range(k)]
        w,h,f=race(q,p)
        assert K==dense_kernel(q,p,w,h,f)
        pairs+=1
        for b,t in product([F(-1),F(1,2),F(1),F(3,2)],[F(0),F(1,3),F(1),F(2)]):
            ok=sign(q,p,K,b,t)
            assert ok==structured_check(q,p,h,f,b,t)
            checks+=1
            passed+=int(ok)
print('pairs',pairs,'checks',checks,'positive',passed,'negative',checks-passed)
q=[F(x,24) for x in (5,5,1,1,6,6)]
p=[F(x,24) for x in (1,1,5,5,6,6)]
K=[[integrate(q,p,i,j) for j in range(6)] for i in range(6)]
for u in ([1,-1,1,-1,0,0],[0,0,0,0,1,-1]):
    s=[(v+(i<2)-F(1,12))/2 for i,v in enumerate(u)]
    def moments(d):
        mu=sum(a*b for a,b in zip(d,s))
        return mu, sum(a*(b-mu)**2 for a,b in zip(d,s))
    x,v=moments(q)
    y,w=moments(p)
    c=sum(K[i][j]*(s[i]-x)*(s[j]-y) for i,j in product(range(6),repeat=2))
    print('example',x,y,v,w,c,(v+w-2*c)/v)

~~~
