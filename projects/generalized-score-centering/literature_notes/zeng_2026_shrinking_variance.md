# Zeng 等的收缩基线

Guanning Zeng、Zhaoyi Zhou、Daman Arora、Andrea Zanette，*Shrinking the Variance: Shrinkage Baselines for Reinforcement Learning with Verifiable Rewards*，[arXiv 2511.03710v2](../references/papers/zeng_2026_shrinking_variance.pdf)，2026-02-18 版本。

- **问题与方法。** 每题可用回答很少，平均奖励估计有噪声。第 3 页 §3.1 式 2–3 从梯度方差转到价值预测误差。第 3–4 页式 6、定理 1 和式 12 讨论同题估计向跨题均值收缩以及系数与题间、题内方差的关系。留一设计要避免同一回答泄漏。
- **证据范围。** 当前核对理论目标和构造，不用其报告的训练效果作为本项目预期。与我们同题内两种留一规则的插值相比，收缩目标、可用信息、代价函数和全错组的更新行为都可能不同。
- **项目检验。** 保留同族的固定混合和只用对角校准。若改进足以进入 1.7B 算法比较，再加入跨题收缩基线，并明确跨题可用信息，检验收益是否只来自缓解奖励估计噪声。
