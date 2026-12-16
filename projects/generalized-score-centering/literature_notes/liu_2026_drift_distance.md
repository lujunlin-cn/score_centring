# 异步训练中，消除漂移后仍有策略距离

Shu Liu、Qi Fang、Shubham Agarwal，*Drift and Distance: When Is Score Centering Enough in Asynchronous RL?*，arXiv:2612.21267v1，2026-12-14。核读第 1、3–8、12–13、20 页。[原件](../references/papers/liu_2026_drift_distance.pdf)

- §2–4 将策略陈旧导致的梯度漂移与行为策略和 learner 的距离分开。第 5 页给出 SGD、批量和评测口径，第 7–8 页及附录 C 第 20 页用局部二次近似讨论距离中的信号与噪声项。固定梯度和 Fisher 矩阵、独立小批噪声是这一步的条件。增加批量主要削减噪声项。
- 这是 SC 与策略距离的直接近邻。我们的原始分数与 SC 同点比较固定已训练参数，计算的是欧氏参数空间的同题估计风险。它没有控制策略距离，也没有单独改变 lag。论文的局部 KL 模型不能直接当作本项目所测量的因果分解。
- 继续验证应比较同参数点不同观测机制，单列实际权重更新与学习指标。用相同参数点的行为分布对照可以排除改变 learner Jacobian 的混淆。[项目复算](../experiments/EXP-002/v1.1/review/group_evidence.md)
