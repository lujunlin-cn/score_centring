# ICML 2027 · 12 字节如何恢复 Score Centering 梯度

TASK-060 · 蓝图 0.2 · 作者已选择 D01-A 和 D02-C。目标为 ICML 2027 主会 Theory。首稿英文，正文只用公式和表格。

**暂题**　*Recovering Score-Centered Gradients from 12 Bytes per Token*

**D01 阶段的开头候选，实际首稿采用 D02-C**

> Score centering needs a probability distribution that the sampler computes and the learner may never see. For a vocabulary of 151,936 tokens, sending one dense row in single precision would take 607,744 bytes. Suppose the sampler can send just 12 bytes of auxiliary information per token and must preserve the counts of its six auxiliary draws. How much of the gradient error can it remove before the message leaves the sampler?

这里的 607,744 是整行 FP32 等价量。模型、序列、主行动、奖励、公共格式及审计另计。12 字节是对每个有效回答位置、每份复本的辅助消息约束。完整重放也可用重新计算得到，通信量和端到端时间是不同问题。

## 四段叙事

**问题**　同一条已生成的回答，行为端掌握分布，学习端只收到有限信息。要求保留原始六抽直方图，学习端才可从同一份消息恢复原始 MC6 对照。先解释可逆性在复核中的价值，再说它的代价。问题是消息能把梯度恢复到什么精度。

**洞察**　六抽可能反复命中同一标签。给定命中集合，命中标签间的概率比例足以确定正计数向量的条件律。六个不同标签各出现一次时，计数已经确定。只命中一个标签时也一样。中间情形才有可以消掉的计数噪声。统计上，把命中了谁与各命中了几次分开。编码上，标签多时可变计数少，标签少时可以把空间让给计数。两点合在一起解释为什么固定字长仍有余量。

**方法**　MC6 发六抽直方图 K。C23 保留同一 K，发送端再按命中集合上的条件计数律独立重抽 23 层，用组合排名把 K 和 24 层合计 L 一起装入 96 位。学习端解出 K/6 与 L/144。单包时层交换性给出条件均值。两份包各自命中随机集合时，总计数会遗漏逐包支持信息，联合最优性另需证明。最后把计数误差经固定反向映射推到参数空间。

**验证**　先列数学预测与失效情形，再按相同输入、同一参考和相同载荷比较。0.6B 的 24 组用于开发，1.7B 的 144 组用于独立确认。两复本各自计算平方误差后取平均，保留所有恒奖组。主表并列 MC6、C23，另列更宽的 TOP32 和调用数不同的单赢家尾部基线。交代额外重抽、误差上升的个别实现、交叉项和数值复核。14B 目前只生成训练快照。

## D02 · 同一主线下的三种结构

选择覆盖下方证据矩阵中的可写范围、首稿无图、正文英文和完整证明附录。每种结构都以 12 字节问题开篇，同时保留反例和成本。可直接口述修改。

| 方案 | 顺序与主句 | 篇幅预算，单位为正文页 | 优势、代价与适用证据 |
|---|---|---|---|
| **A · 从编码到保证** | 开篇与近邻 → 接口与构造 → 单包和双包 → 梯度风险 → 验证 → 局限。*A six-draw histogram takes 94 bits. What can we preserve with the remaining two?* | 1.15 + 1.25 + 1.70 + 1.10 + 1.90 + 0.45 = **7.55** | 推荐。用 94/95/96/97 位的精确证书把算法和定理连起来。须在第 1 页点明风险对象，避免把容量误读成普适下界。 |
| B · 从可恢复误差到编码 | 开篇与近邻 → 梯度风险分解 → 可逆构造 → 单双包边界 → 实证 → 局限。*Only the noise left after fixing which labels appeared is available to this resampling step.* | 1.15 + 1.40 + 1.05 + 1.35 + 2.05 + 0.55 = **7.55** | 适合强调学习器实际得到什么。早期需引入反向映射和条件协方差。现有 Gram 支持实测量，潜在风险保留条件界。 |
| C · 从合并失败到正确解码 | 开篇与接口 → 同总数双包例 → 单包与一般双包证明 → 可逆容量 → 参数风险与验证 → 局限。*Two packets can agree in both totals and still carry different evidence about the sampler.* | 1.15 + 0.75 + 1.80 + 0.95 + 2.35 + 0.55 = **7.55** | 适合突出统计学反例。要解释为什么训练系统会合并消息。当前实验逐复本计分，双包结论由证明承担。 |

推荐 A。若最希望审稿人追问梯度误差中哪部分可恢复，B 把风险对象提到最前。若想以无统一最优解为核心理论结果，C 给出最长的反例证明。

## C 的执行蓝图

| 位置 | 段落顺序与关键句 | 主张编号 |
|---|---|---|
| 摘要与 §1 | 提出每位置 12 B、原计数可逆的要求，随即并列两份有序记录 ((2,48),(0,0)) 与 ((1,24),(1,24))。先问两者应否给同一估计，写出答案所依赖的支持。 | C07、C13 |
| §2 | 定义完整包和固定解码器，算出二元似然比，说明逐包支持揭示的归一因子。*The totals agree. The number of packets that saw both labels differs.* | C07、C14–C15 |
| §3 | 单包完全充分与最小方差。双包先证明零均值正交，再用独立单项式和严格端点范围迫使中间状态同值，比较边界系数得到矛盾，延拓到一般词表。*The obstruction persists even when the decoder keeps both packets intact.* | C16、C17 |
| §4 | 返回消息构造，给出 94/95/96/97 位表和额外计算。给出固定映射下的风险恒等式，说明合并最优性失效与逐份恢复误差下降相容。 | C01、C03、C05、C13、C18、C24 |
| §5 | 仅用两张紧凑结果表呈现跨快照的配对结果和消息成本，列明强基线和逐次失败。种子、有效重抽、数值口径和解释限制进附录。 | C08、C09、C19–C22 |
| §6 及文后 | 近邻与局限，结论回到读者能否合并两份消息。披露、影响、参考文献和完整证明及复算附录。 | C02、C04、C06、C10–C12、C24 |

## A 的早期段落方案，供追溯

| 位置 | 段落顺序与关键句 | 证据编号 |
|---|---|---|
| 标题、摘要、§1 | 用一个有效位置的两端信息差开篇。给出六抽 MC6 的自然对照、等消息预算、保留原始计数的动机。落到估计对象，再列主要发现和直接先例。*Under the same payload limit, the sampler can transmit both the original counts and a less noisy estimate.* | C11、C13、C14、C09 |
| §2 What fits in twelve bytes? | 先定义主行动、辅助抽样、行为行、接收端可见量，再用一次命中和六次全异解释退化情形。列正计数律、组合排名与逆映射。表 1 对照四个解码目标。*Which labels appeared determines how many distinct count vectors remain possible.* | C05、C13–C15 |
| §3 What does one packet preserve? | 单包分解似然，完全性和逐表无偏比较类。两包给出同总数反例，再用零均值正交和二元边界矛盾证明更强结论。*Keeping the support of each packet restores sufficiency of the augmented statistic.* | C07、C15–C17 |
| §4 From counts to gradients | 固定主行动、行为行、轨迹、奖励系数、学习器。推导条件均值、均方误差差、计数分量和支持分量。用实现交叉项衔接 Gram 的识别限度。*The reduction in total error depends on how the learner maps count fluctuations into parameter space.* | C01、C03、C18 |
| §5 Frozen-trajectory evaluation | 固定 L0 全行参考，解释两个规模的证据角色。先报主比较和区间，再报 23 次重抽、不同带宽的强对照、数值路径与反例。表 2 展示风险及成本，表 3 展示两个规模及分种子结果。正文留一个非逐次保证的例子。 | C08、C09、C19–C22 |
| §6 Scope and limitations | 说清能改编码器时何者失效、有限精度、训练收益和模型规模的限制。*The estimates compare reconstructions of the same update direction with the learner held fixed.* | C02、C04、C06、C10、C12、C23 |
| 正文之后 | AI Disclosure Statement、Impact Statement、参考文献、附录。附录 A 正计数核与容量，B 单双包完整证明，C 梯度与识别界，D 估计量、数值条件、题表与敏感性，E 匿名复现清单。 | [官方规则](venue_profile.md) |

## 主张与证据矩阵

沿用旧表 C01–C12 的编号。C09 已用正式审查替代早期假定。C13 起为细化项。表内题组均为固定轨迹，所有审计引用以原始文件为准。

| 编号与预计位置 | 类型及可写到的强度 | 证据与精确位置 | 反例、适用条件与状态 |
|---|---|---|---|
| C01 · 摘要、§4 | 定理。固定映射与独立辅助包下，C23 对 MC6 的期望平方误差下降量等于二者之差的期望平方范数。 | [M §4](reviews/prewriting_math_review.md#L125) · [独立 Gram 审查](../experiments/EXP-002/v1.5/theory/independent_review_gram.md) | 任一固定参考，理想算术。逐次可上升。支持。 |
| C02 · §4、结论 | 撤回“完整梯度方差降低 23/24”。 | [M §4，行 145–152](reviews/prewriting_math_review.md#L145) | 改用 C18。 |
| C03 · §4、附录 C | 12×12 全参数 Gram 给出记录方向的实测二次型。给定相容输入差矩阵及协方差，可得线性映射类内的锐下界。 | [M §4，行 154–170](reviews/prewriting_math_review.md#L154) | 覆盖协方差像空间时等号。只有输出 Gram 时不报告实测潜在风险下界。支持。 |
| C04 · 结论 | 撤回“Gram 完整识别神经网络潜在条件风险”。 | [M §4 的 9+t² 反例](reviews/prewriting_math_review.md#L168) | 共享权重的可行映射类可能更窄。 |
| C05 · §2 表 1 | 指定可逆通道，V=151936、n=6 时，联合恢复 K,L 的 24 层方案恰需 96 位。 | [M §2 状态数](reviews/prewriting_math_review.md#L54) · [编码器](../experiments/EXP-002/v1.4/code/packet_codec.py#L46) | 固定码表、无误差解码、无额外侧信息。支持。 |
| C06 · §2 | 撤回“所有方案通用的 96 位下界”。 | [同格点替代编码](../experiments/EXP-002/v1.4/theory/objections.md#L5) | 允许更换编码核时有反例。 |
| C07 · §3 | 在指定独立随机支持双包模型中，只保留两个总数一般失去充分性。 | [M §3.1](reviews/prewriting_math_review.md#L78) · [二元证书](../experiments/EXP-002/v1.5/theory/packet_boundary.json) | 逐包支持连同总 L 仍充分。支持。 |
| C08 · §5 表 3 | 0.6B 开发，3×8 题，C23 相对 MC6 均方误差下降 30.0944%，95% 区间 [24.3003%, 37.2395%]。 | [RUN-003 审查，行 19–23](../experiments/EXP-002/v1.4/verification/result_audit_run003.md#L19) | 9 个混合组。开发描述，独立复审通过。 |
| C09 · 摘要、§5 表 3、结论 | 1.7B 确认，3×48 题、1,152 回答，下降 45.31%，95% 区间 [42.98%, 47.55%]。 | [R16b 审查，行 39–80](../experiments/EXP-002/v1.5/verification/result_audit_r16b.md#L39) · [原表](../experiments/EXP-002/v1.5/metrics.csv#L23) | 每个种子内部按题组配对重抽 5,000 次。固定三条训练轨迹，独立审查通过。 |
| C10 · §6 | 排除学习收益主张。既有 0.6B 训练对比的不确定性跨零，1.7B 本次确认固定学习器。 | [旧对比](../experiments/EXP-002/v1.1/runs/RUN-002/result_audit.md) · [确认协议](../experiments/EXP-002/v1.5/protocol_freeze.md#L11) | 训练奖励、收敛性与跨任务推广另需证据。 |
| C11 · §1、近邻 | 贡献候选是可逆消息、统计充分性边界和全参数恢复风险之间的联系。 | [近邻逐条核对](../literature_notes/restricted-recovery/prewriting/prewriting_priority_audit.md#L18) | 条件化、独立辅助抽样、量化和枚举编码均有先例。新颖性保留审稿判断。 |
| C12 · §6 | 14B 当前为普通 Score A 轨迹生成。 | [EXP-003 执行冻结，行 3–7](../experiments/EXP-003/v0.3/dispatch/execution_freeze.md#L3) | 当前无 14B 配对恢复效应。初稿结果表只用两个已审查规模。 |
| C13 · §1、§2 表 1 | 全行 FP32 等价 607,744 B。六抽 K 最少 94 位，L 为 95 位，24 层联合 96 位，25 层联合 97 位。 | [M §2，行 54–72](reviews/prewriting_math_review.md#L54) · [实现宽度](../experiments/EXP-002/v1.5/analysis/stats17.py#L24) | MC6 在实验中也用 12 B。辅助消息与整条样本成本有别。已复算。 |
| C14 · §2 | 只用命中项相对概率、全正单纯形逐表无偏且一致有界时，可推逐支持均值约束。 | [M §1](reviews/prewriting_math_review.md#L16) · [绝对概率反例 §4](../experiments/EXP-002/v1.4/theory/objections.md) | 仅有标签访问限制不足。支持。 |
| C15 · §2–3 | 理想模型中 E[K/6 给定 L]=L/144，E[L/144 给定 S]=μ_S，对 S 再平均等于 q。 | [M §2，行 32–52](reviews/prewriting_math_review.md#L32) | 条件于真子集一般与 q 不同。采用数学复核订正。 |
| C16 · §3 | 单包 L 完全且最小充分，固定线性目标的条件均值在指定通道内一致最小方差无偏。 | [M §2 完全性](reviews/prewriting_math_review.md#L46) | 全部正表、平方可积、固定线性目标。支持。 |
| C17 · §3、附录 B | 来自同一未知表的两份独立完整包，n≥3、m≥2 时，非常量固定线性目标不存在全域一致最小方差无偏估计。 | [M §3.1–3.3](reviews/prewriting_math_review.md#L78) · [双包复核](../experiments/EXP-002/v1.5/theory/independent_review_packet_final.md) | 单凭非充分性推不出此结论。需独立的正交与边界证明。首稿主张限两包。 |
| C18 · §4 | 条件于 S，24 层独立平均把计数协方差缩至 1/24。剩余支持变化经参数映射仍有贡献。 | [M §4，行 139–152](reviews/prewriting_math_review.md#L139) | 若给定 S 计数已确定，使用协方差等式，避免零比零。支持。 |
| C19 · §5 表 2 | 1.7B 每份消息 MC6、C23 各 7,142,388 B。各用 3,571,194 个相同原始抽样结果，C23 另有 13,689,577 次条件计数重抽。 | [成本表，144 行](../experiments/EXP-002/v1.5/costs.csv) · [编码流程](../experiments/EXP-002/v1.4/code/wires14.py#L131) | 595,199 有效位置，23 为额外层数。两复本和审计开销另计。无端到端加速推断。 |
| C20 · §5 表 2 | 1.7B 固定轨迹，256 B 的 TOP32 误差更低。12 B 的 Ptail 使用一个辅助标签及其绝对概率。 | [均方误差表，行 23–29](../experiments/EXP-002/v1.5/metrics.csv#L23) · [成本审查](../experiments/EXP-002/v1.5/verification/result_audit_r16b.md#L90) | 访问量与消息成本不同，仅 MC6 和 C23 作配对主比较。 |
| C21 · §5、附录 D | 先差后反的确认降幅 45.63%，95% 区间 [43.28%, 47.88%]。 | [R16b 审查，行 74–80](../experiments/EXP-002/v1.5/verification/result_audit_r16b.md#L74) · [有限精度复核](reviews/prewriting_math_review.md#L172) | 数值路径敏感性，绝对数值误差待界定。 |
| C22 · §5 反例 | 直接路径 288 个题组与复本组合，168 次下降、118 次持平、2 次升高。按题平均后 85 题下降、59 题持平。 | [Gram 诊断表，行 170–172](../experiments/EXP-002/v1.5/diagnostics_gram.csv#L170) · [行 214–216](../experiments/EXP-002/v1.5/diagnostics_gram.csv#L214) | 事后逐行描述。独立复核已从 144 份原始矩阵复现。复本共享轨迹，统计单元为题组。 |
| C24 · §6 | 分层改造可以在相同解码格点改善某些方向。 | [方差对照 §3](../experiments/EXP-002/v1.4/theory/objections.md) | 原行仅改用 C24 编号以免与算法 C23 混淆，保留已有独立条件层定义。 |

矩阵原定位置按 A 留存，当前正文定位以上方 C 执行蓝图为准。细节补证和审查进展见 [research_audit.md](research_audit.md)。D02-C 覆盖英文首稿和证据边界。投稿、对外传输或新实验另行决定。
