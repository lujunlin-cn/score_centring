# StackMC 的拟合与收缩

Brendan D. Tracey、David H. Wolpert。*Reducing the error of Monte Carlo Algorithms by Learning Control Variates*，arXiv 1606.02261v1。 [原文](../references/papers/tracey_2016_stackmc.pdf)

- **方法及证据。** 第 3 页式 (4)、§3.1 和第 4 页式 (7)–(11)，用折外预测构造控制变量。对整个估计器展开平方损失后，最优缩放由一次和二次项决定。系数过大可以增加总误差。
- **局限。** 该推导需知道估计器与控制量的联合矩，并讨论有限样本拟合。它解决一般 Monte Carlo 积分，未直接构造以分数能量为随机分母时的方向约束。
- **对照。** 从完整目标拟合凸混合系数和区分训练内拟合与独立测试均已有方法基础。本项目拟讨论的是未知条件方向下，同一个极端分配能否同时代表所有混合的最坏情形。
