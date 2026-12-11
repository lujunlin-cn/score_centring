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
| TASK-012 | 研究方向与预实验批准 | Human | IN_PROGRESS | 待定 | EXP-001 范围的 Human 批准见 Protocol Freeze，研究方向待定 |
| TASK-013 | EXP-001 Protocol Freeze | GPT + Human | DONE | 2026-12-10 | `experiments/EXP-001/protocol_freeze.md` |
| TASK-014 | EXP-001 CPU 精确枚举实现与执行 | Codex | DONE | 2026-12-10 | `experiments/EXP-001/runs/RUN-001/` |
| TASK-015 | EXP-001 Result Audit | GPT | DONE | 2026-12-10 | `experiments/EXP-001/result_audit.md` |
| TASK-016 | EXP-002 v0.2 协议审查与冻结 | GPT + Human | DONE | 2026-12-11 | `experiments/EXP-002/protocol_freeze.md` |
| TASK-017 | EXP-002 非 Base 双卡探索性预实验 | Codex | IN_REVIEW | 2026-12-10 | `experiments/EXP-002/preflight/report.md` |
| TASK-018 | EXP-002 官方 Base 双卡与数据环境预检 | Codex | IN_REVIEW | 2026-12-11 | `experiments/EXP-002/preflight/base_preflight_report.md` |
| TASK-019 | EXP-002 数据冻结、实现与执行 | Codex | IN_PROGRESS | 待定 | `experiments/EXP-002/runs/` |

## 当前状态

- `idea.md` 已更新为 V1.2；GPT 发现并修正了 V1.1 中的实质性数学与数值错误。
- `research_proposal.md` 已更新为 V2.0；仅建议开展 CPU 精确枚举，不建议启动 LLM 训练。
- Human 已批准 EXP-001 v0.2 的全部 P0–P5。GPT 已完成 Protocol Freeze，记录于 `experiments/EXP-001/protocol_freeze.md`。
- Git 协议基线为 `5bca2ab3dea63b36cbcb8a9a1c7e034876c4d2ca`。正式执行须先经过 GPT 独立代码审查和 Execution Freeze。
- GPT 实现审查批准提交 `5bf1e5c27071095ff50d291e7a3720ed18368413`，单卡昇腾 910B2 主机的静态检查与 3 项基础 Smoke Test 均通过。
- RUN-001 状态为 `COMPLETE`。九项实验均通过精确比较，复现命令通过 12 项测试，GPT 独立结果审计为 `VERIFIED`。
- DLC / GRACE / ABC 仍未完成全文审查，相关新颖性判断保持未决。
- EXP-002 v0.1 独立审查要求修订主要跨 Token 估计量及统计设计。非 Base 预实验已归档 0.8B/2B 同权重诊断和 0.8B 单步尝试，正式 Base 实验待修订后冻结。
- 2026-12-11 已核对官方 Base 权重，两种模型均通过双卡满长工程预检。Reasoning Gym 已通过隔离环境样例测试。EXP-002 v0.2 已提交 Human 审批。
- 2026-12-11 EXP-002 首次正式运行触发采样概率行和校验，在第一组 rollout 入账前停止。失败日志已归档。逐行归一化修复通过独立代码复核，服务器自动链从两套 Base 冒烟门禁重新开始。
- 2026-12-11 09:39（北京时间）EXP-002 修复版通过两模型归一化回归、AdamW 恢复与共享初始点诊断后正式启动。首步 64 条响应奖励全零，已进入第 2 步。运行清单及证据保存在 `experiments/EXP-002/runs/launch_verification/attempt_020c9cf/`。
