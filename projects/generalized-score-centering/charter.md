# Project Charter — Generalized Score Centering under TIM

## 1. 研究主线

训练–推理不匹配（Training–Inference Mismatch, TIM）下，采样器 $q$ 与训练器 $p_\theta$ 不一致，使策略梯度更新出现漂移项。
Score Centering（SC）通过减去采样器条件期望分数 $\bar s_t(h_t)=\mathbb E_q[s_t\mid h_t]$ 消除该漂移。

本项目研究的不是"如何再给 SC 加一个技巧"，而是：

> **Score Estimator 还存在哪些尚未被充分利用的统计自由度？能否建立一个严谨、可验证的一般化理论？**

## 2. 本轮范围（Idea Development + Independent Research Audit + Pre-Experiment Preparation）

四个切入点：

1. **加性中心化项的唯一性**：已知 $c(h)=\mathbb E_q[s\mid h]$ 在"严格条件零均值"约束下唯一。审查其数学边界，研究放宽哪些条件会产生新的估计器自由度。
2. **扩大估计器函数空间（核心方向）**：不再局限于 $s-c(h)$；研究乘法、非线性、条件变换及其组合；建立一般化 Score Estimator 的数学定义、无偏性/漂移约束、可行函数空间与潜在最优解；主动寻找反例和已有等价方法。
3. **是否属于非参数统计问题**：函数空间约束优化、条件期望、Hilbert 空间投影、变分优化、正则化、有限样本估计。不预设答案。
4. **完整梯度方差而非单步方差**：跨 token 梯度协方差；局部估计器优化与完整序列梯度方差优化的区别。

优先级：1–3 为主，4 作为整体理论约束；"偏差约束下最小化梯度方差"仅作为最低优先级拓展，不预设权重。

## 3. 硬约束

- 当前尚未运行实验、尚未编写训练代码；EXP-001 只有在 Human 批准并完成 Protocol Freeze 后才能执行。
- 必须阅读原文，不能仅凭摘要判断创新性；所有文献结论保留原文证据位置。
- 最终决策权属于 Human。

## 4. 角色（按 AGENTS.md）

| 角色 | 本轮职责 |
|---|---|
| Human | 提出方向、批准方案、最终决策 |
| Claude | Idea Development、严谨审查、研究提案撰写 |
| GPT | 文献证据、实验设计、独立审查（本轮已完成数学审查与预实验协议修订） |
| Codex | 代码与实验执行（本轮未介入） |

## 5. 交付物

- `idea.md`：Research Idea V1.2（四方向分析、反例、Gap 判定、候选方案、自我反驳与 GPT 修订记录）。
- `research_proposal.md`：Research Audit / Research Proposal V2.0（问题审计、主张分层、验证计划、风险、决策点）。
- `literature_notes/paper_matrix.csv`、`literature_notes/evidence_notes.md`：证据矩阵与锚点。
- `writing/research_idea_v1.html`：可读报告。

## 6. 明确不做的事

- 不把"Bias–Variance 联合优化"包装成核心创新。
- 不虚构引用、定理编号或实验结果。
- 不覆盖历史归档目录 `历史废废方案1/`。

## 7. 当前状态（2026-12-10）

- Idea V1.2 与 Research Proposal V2.0 已经 GPT 独立审查并修订。
- EXP-001 v0.2 仅覆盖 CPU 精确枚举，等待 Human 批准。
- 不批准 LLM 训练预实验；需先完成数学预实验与 Result Audit。
