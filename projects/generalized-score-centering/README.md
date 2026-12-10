# Generalized Score Centering — Research Package V1.2

本包包含 Claude 的 Idea V1.1 经 GPT 独立审查后的修订稿，以及 CPU 数学预实验协议。

## 当前状态

- `idea.md`：V1.2，已修正数学定义、证明边界和反例数值。
- `research_proposal.md`：V2.0，明确当前只建议 CPU 精确枚举。
- `experiments/EXP-001/spec.md`：v0.2，`READY_FOR_HUMAN_APPROVAL`；尚未批准、冻结、实现或运行。
- `writing/reviews/gpt_independent_review.md`：本轮独立审查报告。
- `literature_notes/`：文献矩阵与证据锚点。

## 执行边界

1. 当前只准备 P0–P5 的 CPU 精确枚举。
2. Human 批准并完成 Protocol Freeze 前，Codex 不得执行。
3. 任何数学枚举通过，只能确认有限维公式，不能证明真实 LLM 中跨 Token 项显著或研究新颖性。
4. 当前不批准 LLM 训练预实验。

## 下一步

Human 审查 `research_proposal.md` 和 `experiments/EXP-001/spec.md`。批准后，由 GPT 完成 Protocol Freeze，再交 Codex 实现和执行。运行结果由 GPT 独立审查。
