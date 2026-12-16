# Gram 表达与可达的最坏情形

A. B. Taylor、J. M. Hendrickx、F. Glineur。*Smooth Strongly Convex Interpolation and Exact Worst-case Performance of First-order Methods*。按 arXiv 1502.05666v2 核查。 [原文](../references/papers/taylor_2017_interpolation.pdf)

- **问题和方法。** §3.2–3.3 附近第 12–13 页，将按内积表达的性能估计问题写成关于 Gram 矩阵的线性约束及半正定约束。可达性取决于向量实现维数及插值条件。
- **对照。** 有限个可见类型下，把未知分数条件均值的内积作为变量也能线性表示风险。仅做这种变换属于已有优化工具。二值奖励下，沿 $\mu$ 投影可求下界，而上下两类的单调排序可共同达到上界。项目证明这两步还有一维实现，因而能免去一般矩阵方法的维数限制。
- **边界。** 原文对象是一阶优化算法的最坏函数。其可达性证明不能直接保证任意固定网络能实现本项目中的条件方向律。
