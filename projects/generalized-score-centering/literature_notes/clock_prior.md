# 固定长度时钟回传的最近先例与同字节对照

2026-12-16 · 路线一 · 独立文献复核与事后计算

**最接近的是两条证据。** Theis 与 Yosri 已经组合公开指数竞赛、减性抖动和双字段消息。Reiß 与 Selk 已有单侧指数观测的鞅补偿恒等式。建议把增量定位到固定辅助赢家接口上，如何用保留一阶矩的截断、单侧乘法误差与落选动作补偿恢复原始向量均值，并证明受限接口的最坏风险。关于“所有 32 位消息的最优算法”，本次找到一个足以改变比较的对照。利用校准字典，同一个 32 位整数可以高频容纳两个较粗时钟包。若允许第二行独立抽样，它保持无偏，值得计入按字节比较。

下文采用[固定长度消息稿](../experiments/EXP-002/v1.2/clock_packet.md)和[有限精度复核](../experiments/EXP-002/v1.2/packet_audit.md)的记号。$p$ 是学习器已知分布，$q$ 是采样器未知分布，$s_i$ 是提前给定的单位有界向量。$E_i$ 为双方可重放、独立于主日志的标准指数随机数。$X$ 为 $E_i/q_i$ 最小的动作，$T=E_X/q_X$。只计一行时，观察范围是 $X,q_X,E$ 与公共独立随机性可生成的函数。$T$ 与 $X$ 独立，$T\sim\mathrm{Exp}(1)$。算法目标是给定主日志后估计 $\mu_q=\sum_iq_i s_i$。本页的额外方案与数值对照供独立复核。

## 1. 已有方法和可核对的增量

| 原始证据 | 原文可直接支持的内容 | 对本文的约束 |
|---|---|---|
| Akyol 与 Rose，On Constrained Randomized Quantization，第 3 页 §II.B、§III，图 2 及式 (10)–(13) | 在压扩变换域加均匀噪声、做均匀量化、减去同一噪声。变换域误差与输入独立 | 取对数为压缩映射即可得到与输入独立的乘法噪声。改为向下取整只是平移网格。有限窗和回退造成的选样条件仍需证明。[原文](https://arxiv.org/pdf/1206.2974v1#page=3) |
| Theis 与 Yosri，Algorithms for the Communication of Samples，第 6–7 页 §3.6–3.7，算法 2，式 (36)–(42)，第 7 页定理 3.5 与第 18 页证明 | 同一协议里出现指数到达、抖动量化、赢家编号和整数坐标。接收端用共享随机数重构被选连续样本 | 原文量化连续提议的位置，按索引与辅助坐标的熵分析成本。这里量化赢家时刻，逐行硬位数受限，学习器还需估计未见动作对固定向量表的贡献。[算法](https://arxiv.org/pdf/2110.12805v3#page=6) · [定理](https://arxiv.org/pdf/2110.12805v3#page=18) |
| Phan、Khisti 与 Louizos，Importance Matching Lemma for Lossy Compression with Side Information，第 19–20 页式 (70)–(72) | 已知赢家与最小时刻，落选指数变量等于各自阈值加相互独立的指数残差 | 该条件律及共同竞赛的输赢比较已有证明。量化后剩余的乘法扰动如何进入未观测动作的补偿项，需单独核算。[原文](https://arxiv.org/pdf/2401.02609v3#page=19) |
| Cohen 与 Kaplan，What You Can Do with Coordinated Samples，第 5 页 §2，及 Cohen，Distance Queries from Sampled Data，第 3–4 页式 (4)、表 1 | 复用随机种子，采中项给数值，落选项给上界。利用这一部分信息估计差值 | 已知种子给未见概率上界已有抽样先例。这里触发阈值与同一行全部竞争者共同确定，赢家概率还有定长编码误差。[第一篇](https://arxiv.org/pdf/1206.5637v6#page=5) · [第二篇](https://www.microsoft.com/en-us/research/wp-content/uploads/2014/08/sdiff.pdf#page=3) |
| Reiß 与 Selk，Efficient estimation of functionals in nonparametric boundary models，第 7–8 页式 (2.3)–(2.4)、定理 2.2 证明 | $Z\sim\mathrm{Exp}(1)$ 时，$\mathbf1_{\{Z<x\}}(1+x-Z)$ 的期望 $x$ 和方差 $1-e^{-x}$ 可由补偿计数过程直接得到，适用于 $x\ge0$ | 给定 $T,r$ 后，把 $x=T(rp_i-q_i)_+$ 代入，正好对应单个落选动作的补偿。把所有坐标与赢家项合并、处理窗口和同一时刻造成的相关性，仍需证明。[原文](https://arxiv.org/pdf/1407.4229v3#page=8) |
| Li 与 El Gamal，Strong Functional Representation Lemma and Applications to Coding Theorems，第 2–3 页定理 1 及泊松表示，第 12 页附录 A | 公共随机性下传输选中索引，按互信息及附加项控制期望码长 | 跨前缀可变长或可等待的传输场景应考虑熵编码。该保证并未规定每处至多 24 或 32 位。[原文](https://arxiv.org/pdf/1701.02827v4#page=2) |
| Ben Basat、Mitzenmacher 与 Vargaftik，How to Send a Real Number Using a Single Bit，第 27 页推论 10 | 已知区间的实数可用一比特与共享随机数无偏估计，给出具体方差 | 编码一个标量的无偏性通常无法传递到含阈值、倒数、截断的估计器。必须检查整个解码函数的积分。[原文](https://arxiv.org/pdf/2010.02331v4#page=27) |
| Kobus 与 Gündüz，Speculative Decoding via Exponential Races，第 3 页算法 1，Fanucci 与 El Hassani，Gumbel Substitution，第 4–7 页式 (2)–(7) | 共享随机数在不同分布上竞争、比较赢家、重放训练器 token 都有直接先例 | 本目标使用主回答之外的新噪声恢复相同的中心向量。原始生成动作的奖励与其赢家噪声有相关性。主轨迹直接换 token 可改变目标。[指数竞赛解码](https://arxiv.org/pdf/2504.15475v1#page=3) · [RL 预印本](https://arxiv.org/pdf/2611.27375v1#page=4) |

稀疏蒸馏已给精确头部、带基线尾部估计及固定批次的稀疏梯度回传。若行为与学习分布可共址，应把完整中心、末隐状态重建和正负残差成对抽样计入相应系统对照。公开噪声下的二元控制变量、已知随机效用的差分约束、独立先导代理积分已有直接先例。[此前查重 §2–3](route_one_prior.md) · [DWE 定理 1–2](../references/papers/zhang_2026_distillation_errors.pdf#page=17) · [Sampler Replay 定理 1](../references/papers/aghajohari_2026_sampler_replay.pdf#page=4)

### 1.1 量化器中值得保留的推导

令 $C=A\exp(h(\lfloor\log(T/A)/h+U\rfloor-U))$，$U$ 为每行新抽的连续均匀数。给定整行时钟，$r=C/T$ 在对数域均匀于 $[-h,0]$。这一步与常规减性抖动相同。$r\le1$ 保证 $(rp_i-q_i)_+\le r(p_i-q_i)_+$，落选触发的预期个数和总方差可控。对 $W=\{A\le T\le B\}$，
$$
 E[(T-1)\mathbf1_W]=Ae^{-A}-Be^{-B}.
$$
取 $B=RA$ 时，令右侧为零唯一给出 $A=\log R/(R-1)$。于是 $E[T\mid W]=1$，不必恢复真实 $T$。在 $W$ 外用未修正的 $s_X$ 仍无偏，因为 $X$ 与 $T$ 独立。若按赢家概率或按 token 身份直接截断，通常不具备相同的窗口均值。公共噪声的作用依赖于它与行为侧采样的准确对应关系。固定时钟或只条件于码字时，逐次恢复不具有相同的均值保证。

**同接口的替代。** 若编码器可读取 $q_X$，双方还知道它的确定正下限 $b_0$，可以对 $-\log q_X$ 直接做单侧减性抖动。令 $m=\lfloor2^b/M\rfloor$，$h=\log(1/b_0)/(m-1)$，
$$
 J=\lfloor-\log(q_X)/h+U\rfloor,\quad C=E_X\exp\{h(J-U)\}.
$$
则 $0\le J<m$，$r=C/T$ 仍服从相同的对数均匀分布。此时全量使用 $E T=1,\operatorname{Var}T=1$，无窗口回退。对严格正的 FP32 原始权重和行和小于 2 的归一化律，数学上可用 $b_0=2^{-150}$，若有原始零权重须限制到其正支持，且在该支持上重新核对估计器。将旧 A32 留出摘要代入[单行上界](../experiments/EXP-002/v1.2/packet_audit.md)，24 位直接编码为 0.603937，窗口方案为 0.405709。32 位直接编码为 0.386377，窗口方案为 0.385444。后两者上界很接近，单一 32 位对照难单独证明窗口的实际价值。这里的下限只用于协议设计，受限解码器没有访问实际 $q_X$。[原抽样行校验](../experiments/EXP-002/v1.1/code/runtime11.py#L149)

## 2. 相同位数允许的第二个对照

### 2.1 双行字典与无偏回退

下述构造是本文的对照建议。设 $M$ 个动作，每个动作配 $m$ 种消息状态，含窗外回退。双方事先共享一个 $k$ 项 token 字典 $\mathcal H$。只要
$$
 M m + (k m)^2\le2^b ,
$$
就可用长度为 $b$ 的一个整数表示一行任意状态，或两行都在字典内时的两个有序状态。两行必须使用独立的时钟和抖动。用双方已知且与这两行独立的额外公平位选定一个回退行编号。只要 $X_1,X_2\in\mathcal H$，就发送两个有序状态并输出两个估计的平均，否则发送回退行的完整状态并输出该行估计。两个分支用完全相同的单行估计器、标量档数与参数。

令每行结果为 $Z_1,Z_2$，令 $F$ 表示未能编码两个状态。对给定两行，输出 $Z$ 的条件均值恰为 $(Z_1+Z_2)/2$。因此方案对主日志条件无偏。每行单独风险 $V=E\|Z_i-\mu_q\|^2$ 时，
$$
 E\|Z-\mu_q\|^2
 =\frac V2+\frac14 E[\mathbf1_F\|Z_1-Z_2\|^2]
 =V-\frac14 E[\mathbf1_{F^c}\|Z_1-Z_2\|^2].
 \tag{1}
$$
对同档数的一行方案，新增的抽样不会增加均方误差。对一行更细量化的方案，两边的 $V$ 已有变化，需实际比较。该编码需要两条独立回复，超出单行接口的权限。在固定行数与固定字节的两个试验上要分别核算。

纯编号 $m=1$ 还有一个简洁的例子。若输出是 $s_X$ 或单位系数 $s_X-s_{Y_p}+\mu_p$，可以只传无序赢家对，因为两行的学习器分数之和不需要配对。给所有 $M(M+1)/2$ 个含重复的无序对公开随机置换，取前 $2^b-M$ 个为可编码对。对 $M=151936,b=32$，任一对落入字典的概率为 0.37209194。取期望后式 (1) 给风险降幅 18.6046%。可用全体无序对的连续循环编号加独立均匀位移取模达到相同的逐对纳入概率。二次抽样成本仍需支付。复杂时钟补偿的解码依赖于赢家与同一行的 $E_X$，故下文均采用有序字典。

### 2.2 0.6B 归档中的单个主动作覆盖情况

将 RUN-002 三个种子各 32 道校准题的 209,027 个主动作按出现次数排序，同频按 token 编号升序。按 $k=\lfloor\sqrt{2^b-Mm}/m\rfloor$ 选前 $k$ 项。只在先前留出集 192 题的 409,229 个主动作统计覆盖。设每条响应对应的权重 $a=(8R-\sum R)/56$，按 $a^2$ 加权的分母为 $2,288,000/56^2$。

| 位数 | 每赢家总档数 $m$ | 字典 $k$ | 未覆盖主动作 | 普通覆盖率 | 按 $a^2$ 覆盖率 |
|---|---:|---:|---:|---:|---:|
| 24 | 1 | 4,077 | 915 | 99.7764% | 99.7972% |
| 32 | 1 | 65,534 | 92 | 99.9775% | 99.9801% |
| 32 | 48 | 1,364 | 1,166 | 99.7151% | 99.7421% |
| 32 | 110 | 594 | 3,180 | 99.2229% | 99.3483% |

这是原始主动作的频数，辅助回复从同一条件分布重新独立抽取后，双命中概率取决于每个前缀的 $q(\mathcal H)^2$。旧日志没有存全部概率行，表内覆盖率无法替代真实的双命中率。字典内容由校准集确定，选取展示的档数使用了事后资料，结果供设计对照。若 $k=1,364$，直接按每个 ID 18 比特存完整有序字典需 3,069 字节。用于许多位置时应按真实分发次数摊销。

### 2.3 从历史主动作得到一个有条件的误差上界

本节给出可复核的压力测试。它把观测到的覆盖频数转成未知命中质量的上限，再代入双行方案。只在下列采样假设下成立。给定此前已生成的有效 token 与校准字典，当前各个有效动作的条件边缘律等于日志参考行为律。允许同组至多八条回答在同一时刻任意相关，要求之后的条件边缘律仍正确。假设校准区先封存，字典只随校准材料变化。旧代码记录了按微批划分的生成器、随机状态、FP32 行哈希与归一化资料。仅凭这些收据无法证明独立随机性和完整条件律。[历史抽样及状态](../experiments/EXP-002/v1.1/code/runtime11.py#L107) · [历史封存与分区](../experiments/EXP-002/v1.1/runs/RUN-002/verification/provenance/review.md)

记 $d_j=q_j(\mathcal H^c)$。按时间块 $l$ 记录当前未命中个数 $C_l\in[0,L]$，$\mathbb E[C_l\mid\mathcal F_{l-1}]=D_l=\sum_{j\in l}d_j$，其中 $L=8$。早停回答后续贡献为零。由凸函数在 $[0,1]$ 上的弦线界，
$$
 E[e^{-\lambda C_l/L}\mid\mathcal F_{l-1}]
 \le1-(1-e^{-\lambda})D_l/L .
$$
将各块的 $\exp\{[(1-e^{-\lambda})D_l-\lambda C_l]/L\}$ 相乘，期望至多 1。对所有 $M$ 个校准排序前缀字典使用并集界。同时对 $\lambda\in\{0.01,0.02,\ldots,1.00\}$ 的 100 个候选取并集，得到该采样模型下至少 95% 的覆盖保证
$$
 \sum_j d_j\le
 \frac{\lambda\sum_l C_l+L\log(100M/0.05)}{1-e^{-\lambda}}.
 \tag{2}
$$
若候选字典来自其他排序，或选取网格之外的参数，相应的选择也需校正。由于这是先前看过的材料，式 (2) 说明在模型和参数给定时会得到什么范围。新的独立验证需要在看结果前固定选择规则。优势系数在得知奖励后才可计算。用 $56^2a_j^2\le49$ 及实测分母给 $\bar d=\sum a_j^2d_j/\sum a_j^2$ 上界，避免把奖励当成可预测量。

记窗口活跃概率为 $w$、条件时间方差为 $v$、量化比例 $r$ 的均值、二阶矩与标准差为 $\rho,\nu,\sigma$，$g$ 为预先在校准区估计的乘数。每处单行风险满足
$$
 V\le V_{\max}=1+w g^2(\rho+v\nu+\sigma^2).
$$
这是[有限精度复核 §3](../experiments/EXP-002/v1.2/packet_audit.md)中的单行界将 TV 及二阶矩替换为 1 后得到的结果。另外，对任何赢家 $X$，有
$$
 E[\|Z_i-\mu_q\|^2\mid X]\le H_{\max}
 =4(1-w)+w[(2+g\sigma)^2+g^2(\rho+v\nu)] .
$$
事实上，活跃时给定 $r,X$ 并对 $T$ 与落选残差平均，均值误差为
$f_Xs_X-E_q[f_i s_i]+g(\rho-r)\mu_p$，其中 $0\le f_i\le1$。再对 $r$ 取均方根，得 $2+g\sigma$ 上界。时间波动与落选补偿的条件方差迹分别由 $g^2v\nu$ 和 $g^2\rho$ 控制。非活跃时误差范数至多 2。

用 $\mathbf1_F\le\mathbf1_{\{X_1\notin\mathcal H\}}+\mathbf1_{\{X_2\notin\mathcal H\}}$，每行与另一行独立，另一行均值误差为零。式 (1) 的第二项至多 $d_j(H_{\max}+V_{\max})/2$。当不同前缀使用独立辅助流，以 $a_j^2$ 加权后，

$$
 \frac{E\|\widehat G-G\|^2}{\sum_j a_j^2}
 \le\frac{\bar V}{2}+\frac{\bar d}2(H_{\max}+V_{\max}).
 \tag{3}
$$

取 $b=32,m=48,k=1364$，$R=4096$，$\lambda=0.25$，校准乘数 $g=0.7378079135542791$。以 A32 原留出区的加权 TV 平均及二阶矩上界代入。单行 48 档的 $\bar V$ 上界为 0.432655，$H_{\max}=5.086709$，$V_{\max}=1.946142$。由式 (2) 得 $\sum d_j\le2024.225$ 及 $\bar d\le0.0433510$。双行界 (3) 为 **0.368768**。若进一步假定每个有效 token 在逐条展开后都服从对应条件律，可用 $L=1$，得到 0.322219。相同 32 位但完整一行 28,268 档的原上界为 **0.385444**。这里双行界额外依赖式 (2) 的条件概率假设。不同估计器的两个上界无法确定实际 MSE 的排序，更不能据此推断 Qwen 的真实梯度改善。

## 3. 执行成本和证据范围

- 同样的 32 位响应，一行完整时钟计划需产生 $151936\times409229=62,176,617,344$ 个指数时钟，双行字典计划需 124,353,234,688 个。行为侧使用完整行时，两条时钟可以在同一概率行扫描中归约，但随机数和逐项比较成本仍在。学习器可以只重放实际收到的行。所有辅助种子或计数器、额外公平位和字典若逐消息发送，均计入实际载荷。旧 A32 时序是原实现的参考，未测得新编码器在 910B2 上的吞吐。[旧机时分解](../experiments/EXP-002/v1.2/trial_design.md#53-六卡资源敏感性)
- 同样调用行数的比较应包含普通赢家、整行公共噪声、完整赢家概率加公共噪声、直接对数概率编码与窗口编码。若只比较同样字节，建议加入双行字典、跨位置 18 位打包和可变长候选。无序对比有序对省码字，但在两个共种子估计中，只有解码函数无须赢家对应到各自时钟时才可使用无序对。
- 若主张量化成本在真实系统有用，先在同一冻结快照上报告有序字典双命中率、未覆盖动作的风险贡献、整组偏差与方差、实际网络字节、行为侧与学习器侧附加耗时、显存和随机流一致性。每侧都能访问完整概率行的情况另有精确中心基线。这个计算无法从当前归档中的平均 TV、主 token 和联合 Gram 重建。
- 检索截至 2026 年 12 月 16 日。核对 companded subtractive dither、log-domain quantization、coordinated weighted sampling、Poisson functional representation、relative entropy coding、importance matching、Gumbel sampling、score centering、sparse distillation 与单侧边界估计。现有材料已覆盖各个组件，在已核原文中尚未定位完整复现“窗口均值约束、定长赢家时钟、全参数负差恢复以及受限行接口风险首项”的定理。检索覆盖有限，首创性仍需独立评估。

## 4. 复查脚本

在项目的 [EXP-002 v1.2](../experiments/EXP-002/v1.2) 目录用 Python 3.11 与 NumPy 运行以下代码。校验使用仓内原始证据及 SHA-256。重算旧日志频数和解析上界，不产生新轨迹。

~~~python
import json
import math
from collections import Counter
from pathlib import Path

from archive_access import ARCHIVE, HASHES_SHA, K, SEEDS, VOCAB, records, row_digest, sha, trace_check

manifest = (ARCHIVE / "hashes.json").read_bytes()
assert sha(manifest) == HASHES_SHA
catalog = {row["path"]: row for row in json.loads(manifest)["files"]}
counts = {"cal": Counter(), "hold": Counter()}
weights = Counter()
for seed in SEEDS:
    data = records(None, seed, catalog)
    for label, groups in (("cal", 32), ("hold", 64)):
        for index in range(groups):
            row = data[f"diagnostics/{label}/row_{index:03d}.json"]
            trace = data["diagnostics/traces/" + row["semantic_id"] + ".json"]
            trace_check(trace, row["binding"], data["policies.json"], label, index)
            assert row_digest(trace) == row["trace_sha256"]
            successes = sum(trace["rewards"])
            for output in trace["outcomes"]:
                counts[label].update(output["tokens"])
                if label == "hold":
                    weight = (K * output["reward"] - successes) ** 2
                    for token in output["tokens"]:
                        weights[token] += weight

assert counts["hold"].total() == 409229 and weights.total() == 2288000
order = sorted(range(VOCAB), key=lambda i: (-counts["cal"][i], i))
for bits, states in ((24, 1), (32, 1), (32, 48), (32, 110)):
    size = math.isqrt(2**bits - VOCAB * states) // states
    assert VOCAB * states + (size * states) ** 2 <= 2**bits
    misses = sum(counts["hold"][i] for i in order[size:])
    weighted_misses = sum(weights[i] for i in order[size:])
    coverage = 1 - misses / counts["hold"].total()
    weighted_coverage = 1 - weighted_misses / weights.total()
    print(bits, states, size, misses, coverage, weighted_coverage)
    if states == 48:
        missing_48 = misses

raw = Path("weighted_tv.json").read_bytes()
assert sha(raw) == "21d5a1d396358fb16cbeec407266702910d7aa1f37022170a99897cffb6564a8"
tv = json.loads(raw)
gamma = tv["calibration_gamma"]
summary = tv["summaries"]["hold"]["pooled"]
mean, upper = summary["tv_weighted"], summary["tv2_max"]


def bounds(probability, time_variance, width):
    rho = -math.expm1(-width) / width
    second = -math.expm1(-2 * width) / (2 * width)
    noise = second - rho**2
    primary = 1 - 2 * gamma * rho * (1 - mean)
    primary += gamma**2 * (rho + time_variance * second * upper + noise)
    worst = 1 + gamma**2 * (rho + time_variance * second + noise)
    fixed = (2 + gamma * math.sqrt(noise))**2
    fixed += gamma**2 * (rho + time_variance * second)
    return (
        1 + probability * (primary - 1),
        1 + probability * (worst - 1),
        4 + probability * (fixed - 4),
    )


ratio = 4096
left = math.log(ratio) / (ratio - 1)
right = ratio * left
probability = math.exp(-left) - math.exp(-right)
time_variance = 1 - left * right
for bits in (24, 32):
    states = 2**bits // VOCAB
    width = math.log(ratio) / (states - 2)
    direct = 150 * math.log(2) / (states - 1)
    print(bits, bounds(probability, time_variance, width)[0], bounds(1, 1, direct)[0])

base, worst, fixed = bounds(probability, time_variance, math.log(ratio) / 46)
print("single", base, worst, fixed)
for block in (8, 1):
    total = (0.25 * missing_48 + block * math.log(100 * VOCAB / 0.05)) / (-math.expm1(-0.25))
    miss_rate = min(1, 49 * total / weights.total())
    print(block, total, miss_rate, base / 2 + (worst + fixed) * miss_rate / 2)
~~~
