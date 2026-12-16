# EXP-002 v1.0 的文献边界

2026-12-14 · TASK-032 · 按 [PDF 版本与 SHA-256](../references/paper_sources.json) 回查，页码使用 PDF 自带页码。围绕单条梯度、同题留一基线、偏差与组内协方差检索了 RLOO、weighted leave-one-out、cross-sample covariance、finite group variance、shrinkage 和 training–inference mismatch。以下为原文定位审查，未完成所有近邻的全文审稿或代码复现。原 [18 篇矩阵](paper_matrix.csv) 保留初始证据等级。TASK-010 全文审查仍待完成。

## 三篇直接决定预实验怎么做的工作

| 重点阅读 | 已有结果 | 还须实际检验 |
|---|---|---|
| [Huang 等](huang_2026_variance_aware.md) | 公式 31 已有完整梯度能量留一。公式 21、45 已写组内协方差。 | 同一个问题上改用随机、相互依赖的留一基线时，协方差变化能否逆转单项排序。|
| [Han 与 Hu](han_2026_baselines_sc.md) | 命题 9 给出样本协方差的精确方差和最优常数基线。命题 15 给出 token 级额外偏差。 | 非线性的加权留一分母、期望保持条件、整组校准与独立留出。|
| [Zeng 等](zeng_2026_shrinking_variance.md) | 已用留一构造和收缩缓解小样本基线噪声。 | 在同一可计算代理族内，完整参数 Gram 是否比对角或固定混合更有用。|

**本项目的归纳**。单独提出留一、按梯度能量加权、缩放优势、组内存在协方差或最优常数基线都不足以构成核心创新。新的候选是将任意对称留一基线的跨回答协方差写成给定共同同伴后的平方范数，再寻找使单条和整组排序反转的充分证据，最后看是否能用独立校准修正。需要进一步对照 U 统计量投影、交叉拟合控制变量和多样本得分估计器的已有等价表达。该文献检索不支持首创断言。

均匀留一是可检验的退化情形。令 $S$ 是均值已知为零的分数，$\mu=E[RS]$，$m=E\|S\|^2$。在固定题目下，均匀留一相对使用真实平均奖励的常数基线，多出 $[m\operatorname{Var}(R)+\|\mu\|^2]/[K(K-1)]$ 的方差。第一项来自基线估计误差，第二项来自相互依赖。合并后正好恢复 Han 与 Hu 公式 20。若不恢复这一特例，应退回数学审查。

## RUN-002 后的补充核对

2026-12-16，TASK-040。以下两项为结果出来后的近邻核查，供 GPT 与 Claude 独立审查创新边界。

- Wu 与 Gagnon-Bartsch 在随机实验中将交叉协方差写成两项预测差的乘积，对共同保留的观测条件化，再对随机化取期望。删二构造已有先例。本项目还要说明向量分数、给定题目后的同分布假设和采样分布下的零均值如何使两个条件矩相同，才能得到平方范数。见附录 C 第 26–27 页式 59–62。[The LOOP Estimator，arXiv 1708.01229v1](../references/papers/wu_2017_loop.pdf)
- 标准 PRESS 用全样本残差除以 $1-h_i$ 得到删一残差。令加权截距回归的设计列为 $\sqrt{F_i}$，响应为 $\sqrt{F_i}R_i$，则帽子矩阵的对角元恰为 $F_i/\sum_j F_j$。故留一残差的杠杆缩放可由已有公式直接导出。本项目的拟合项和缩放差来自对这一特例做代数展开。公式定位为 `OLSInfluence.resid_press`。[statsmodels 源码](https://www.statsmodels.org/stable/_modules/statsmodels/stats/outliers_influence.html#OLSInfluence.resid_press)

## 其余近邻的原文锚点

| 原文和版本 | 位置 | 对本项目的限制 |
|---|---|---|
| [Marek 与 Ryabinin，2609.20807v1](../references/papers/marek_2026_score_centering.pdf) | 第 5 页式 3–5，第 12 页式 7 | 中心分数以采样测度为准。区分精确中心和用尾部近似时的误差。|
| [Li 等，OTB，2602.07078v2](../references/papers/li_2026_optimal_token_baseline.pdf) | 第 13–14 页式 28–34、C.2，第 16 页式 43–46 | 跨 token 作用及 logit 内积近似已有推导。区分同一轨迹内的不同位置和不同回答间的相互依赖。|
| [Zhao 等，2610.04766v1](../references/papers/zhao_2026_variance_optimal.pdf) | 第 6–7 页定理 4.4–4.5，附录 A.4–A.5 | 正交分解针对动作序列的残差，最优投影依赖可实现类。不能直接断言留一基线的回答间交叉项消失。|
| [Li 等，DLC，2610.40945v1](../references/papers/li_2026_discrepancy_lag.pdf) | 第 11–13 页 §7、表 3、算法 1 | 已区分数值失配与策略落后，采用不同校正。只做两项分解无法建立独立贡献。|
| [Li 等，GRACE，2612.02058v2](../references/papers/li_2026_refresh_reweight.pdf) | 第 3–5 页定理 3.1、3.3、算法 1 | 分析有界权重与前缀支持偏差。T2 方差小仍不能说明策略真实梯度偏差小，1.7B 应控制刷新。|
| [Pan 等，ABC，2609.36058v1](../references/papers/pan_2026_abc.pdf) | 第 5 页定理 2 式 8–10，第 8 页算法 1 | 动作优势与价值估计构成带解析校正的轨迹控制变量。与本轮仅从其他回答取标量的可实现类不同。|

检索到的论文中，Huang、Zeng 两篇补充了原矩阵。形式相近的工作仅能用来定对照，论文中的训练效果不能直接移作 Qwen3-0.6B 的效应依据。若后续找到给出同一平方范数公式的工作，理论贡献应降为已有分解在 TIM 下的应用，另审是否还有实验或方法增量。[结构化证据表](pilot_evidence.json)
