# Tasks — Generalized Score Centering under TIM

状态规范：TODO / IN_PROGRESS / BLOCKED / IN_REVIEW / DONE / CANCELLED。

| ID | Task | Owner | Status | Due | Deliverable |
|---|---|---|---|---|---|
| TASK-001 | 精读 14 篇核心文献并建立证据锚点 | Claude | DONE | 待定 | `literature_notes/evidence_notes.md` |
| TASK-002 | 补充检索 TIM / 控制变量 / 非参数基线相关工作 | Claude | DONE | 待定 | `literature_notes/paper_matrix.csv` |
| TASK-003 | 方向一：加性中心化唯一性边界 | Claude + GPT | IN_REVIEW | 待定 | `idea.md` §2 |
| TASK-004 | 方向二：一般化 Score Estimator 函数空间 | Claude + GPT | IN_REVIEW | 待定 | `idea.md` §3 |
| TASK-005 | 方向三：非参数统计视角审计 | Claude + GPT | IN_REVIEW | 待定 | `idea.md` §4 |
| TASK-006 | 方向四：完整梯度方差与跨 Token 协方差 | Claude + GPT | IN_REVIEW | 待定 | `idea.md` §5 |
| TASK-007 | Research Audit / Research Proposal V2 | GPT | DONE | 2026-12-10 | `research_proposal.md` |
| TASK-008 | 候选方案与自我反驳 | Claude | DONE | 待定 | `idea.md` §8–§9 |
| TASK-009 | 可读版 HTML 报告 | GPT | DONE | 2026-12-10 | `writing/research_idea_v1.html` |
| TASK-010 | 补充文献全文审查（DLC / GRACE / ABC / 2610.04766） | GPT | TODO | 待定 | `literature_notes/` |
| TASK-011 | 独立数学审查与审查报告 | GPT | DONE | 2026-12-10 | `writing/reviews/gpt_independent_review.md` |
| TASK-012 | 研究方向与预实验批准 | Human | TODO | 待定 | Human decision record |
| TASK-013 | EXP-001 Protocol Freeze | GPT + Human | TODO | 待 Human 批准 | `experiments/EXP-001/spec.md` |
| TASK-014 | EXP-001 CPU 精确枚举实现与执行 | Codex | BLOCKED | 待 Protocol Freeze | `experiments/EXP-001/runs/` |
| TASK-015 | EXP-001 Result Audit | GPT | TODO | 待 Codex 交付 | `experiments/EXP-001/result_audit.md` |

## 当前状态

- `idea.md` 已更新为 V1.2；GPT 发现并修正了 V1.1 中的实质性数学与数值错误。
- `research_proposal.md` 已更新为 V2.0；仅建议开展 CPU 精确枚举，不建议启动 LLM 训练。
- `experiments/EXP-001/spec.md` 为 v0.2，状态 `READY_FOR_HUMAN_APPROVAL`，尚未批准、冻结、实现或运行。
- 当前仓库是否已初始化 Git 尚未验证。Protocol Freeze 前必须建立 Git repository 并记录 commit SHA。
- DLC / GRACE / ABC 仍未完成全文审查，相关新颖性判断保持未决。
