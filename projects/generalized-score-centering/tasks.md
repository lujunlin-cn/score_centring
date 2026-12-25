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
| TASK-010 | 补充文献全文审查（DLC / GRACE / ABC / 2610.04766） | GPT | IN_REVIEW | 2026-12-16 | [DLC](literature_notes/li_2026_discrepancy_lag.md) · [GRACE](literature_notes/li_2026_refresh_reweight.md) · [ABC](literature_notes/pan_2026_abc.md) · [Zhao](literature_notes/zhao_2026_variance_optimal.md) |
| TASK-011 | 独立数学审查与审查报告 | GPT | DONE | 2026-12-10 | `writing/reviews/gpt_independent_review.md` |
| TASK-012 | 研究方向与预实验批准 | Human | IN_PROGRESS | 待定 | EXP-001 范围的 Human 批准见 Protocol Freeze，研究方向待定 |
| TASK-013 | EXP-001 Protocol Freeze | GPT + Human | DONE | 2026-12-10 | `experiments/EXP-001/protocol_freeze.md` |
| TASK-014 | EXP-001 CPU 精确枚举实现与执行 | Codex | DONE | 2026-12-10 | `experiments/EXP-001/runs/RUN-001/` |
| TASK-015 | EXP-001 Result Audit | GPT | DONE | 2026-12-10 | `experiments/EXP-001/result_audit.md` |
| TASK-016 | EXP-002 v0.2 协议审查与冻结 | GPT + Human | DONE | 2026-12-11 | `experiments/EXP-002/protocol_freeze.md` |
| TASK-017 | EXP-002 非 Base 双卡探索性预实验 | Codex | IN_REVIEW | 2026-12-10 | `experiments/EXP-002/preflight/report.md` |
| TASK-018 | EXP-002 官方 Base 双卡与数据环境预检 | Codex | IN_REVIEW | 2026-12-11 | `experiments/EXP-002/preflight/base_preflight_report.md` |
| TASK-019 | EXP-002 首轮正式 Base 执行 | Codex | CANCELLED | 2026-12-11 | `experiments/EXP-002/runs/launch_verification/attempt_020c9cf/` |
| TASK-020 | EXP-002 训练速度优化与后端验证 | Codex | IN_PROGRESS | 待定 | `experiments/EXP-002/optimization/` |
| TASK-021 | EXP-003 Qwen3 Dense 双模型概率与 Score 预检 | Codex | IN_REVIEW | 2026-12-12 | `experiments/EXP-003/preflight/runs/RUN-002/report.md` |
| TASK-022 | EXP-002 v0.3 Countdown、双卡门禁和六个 Qwen3 Base 训练条件 | Codex | CANCELLED | 待定 | `experiments/EXP-002/v0.3/`，Human 改用后训练权重，后续按 v0.4 执行 |
| TASK-023 | EXP-002 八卡预检并行编排与设备分配脚本 | Codex | IN_REVIEW | 待定 | `experiments/EXP-002/v0.3/launch_8card_preflight.sh` |
| TASK-024 | EXP-002 双机各四卡预检、跨容器阶段同步与汇总 | Codex | IN_REVIEW | 待定 | `experiments/EXP-002/v0.3/launch_2x4_preflight.sh` |
| TASK-025 | EXP-002 v0.4 后训练版 Qwen3 双容器部署与共享资产校验 | Codex | DONE | 2026-12-13 | `experiments/EXP-002/v0.4/report.md` |
| TASK-026 | EXP-002 v0.4 后训练模型四阶段门禁、六个训练条件与诊断 | Codex | BLOCKED | 待定 | 两模型在唯一格式重试中均无法达到 7 个混合组，正式训练 0/6。[RUN-001](experiments/EXP-002/v0.4/runs/RUN-001/report.md) |
| TASK-027 | EXP-002 v0.5 双题库与提示筛选、独立确认、六个种子条件及统计诊断 | Codex | BLOCKED | 待定 | 0.6B 在 A 和 C 各为 0/256，触发联合停止。 [协议](experiments/EXP-002/v0.5/spec_v0_5.md) · [运行报告](experiments/EXP-002/v0.5/report.md) · [独立审查](experiments/EXP-002/v0.5/result_audit.md) |
| TASK-028 | 最后一轮预实验的必要性、门槛敏感性与 EXP-003 准入决策 | GPT + Codex | DONE | 2026-12-13 | [门槛复核与提案](experiments/EXP-002/pilot-review/decision.md) |
| TASK-029 | EXP-002 v0.6 独立确认、真实梯度、六条件与准入审查 | Codex + GPT | BLOCKED | 研究者另定全量窗口 | [协议](experiments/EXP-002/v0.6/spec_v0_6.md) · [冻结](experiments/EXP-002/v0.6/protocol_freeze.md) · [阶段报告](experiments/EXP-002/v0.6/report.md) · [阶段审查](experiments/EXP-002/v0.6/result_audit.md) |
| TASK-030 | EXP-002 连续 30 小时排程与 EXP-003 七天训练、诊断及精度预算 | Codex + GPT | IN_REVIEW | 2026-12-14 | [资源规划](experiments/EXP-003/compute_budget.md) · [复算工具](experiments/EXP-003/compute_budget.py) |
| TASK-031 | 单机四卡共享采样、veRL 异步搬运、保序预取、并行评测与初始 logits 缓存 | Codex | IN_REVIEW | 工程验证窗口 | [四卡报告](experiments/EXP-002/v0.6/engineering/single_host_report_20261214.md) · [证据](experiments/EXP-002/v0.6/logs/single_host_20261214.tar.gz) · 主测 21/23，独立重放 24/24，历史 FP32 逐位对照失败 |
| TASK-032 | EXP-002 v1.0 单机四卡 0.6B 预实验设计、理论复核与 1.7B / 14B 决策规则 | GPT + Codex | IN_REVIEW | 2026-12-14 | [协议草案](experiments/EXP-002/v1.0/spec_v1_0.md) · [交互图](experiments/EXP-002/v1.0/decision.html) · [核对记录](experiments/EXP-002/v1.0/review/record_review.md) |
| TASK-033 | EXP-002 v1.1 末轮四卡 0.6B 预实验重设计、题组隔离与焕新训练任务交接 | GPT + Codex | IN_REVIEW | 2026-12-14 | [方案](experiments/EXP-002/v1.1/spec_v1_1.md) · [训练任务](experiments/EXP-002/v1.1/training_job.md) |
| TASK-034 | EXP-002 v1.1 单机入口、完整梯度内积、恢复、工程计时及独立实现审查 | Codex + GPT | IN_REVIEW | 正式启动前 | [协议冻结](experiments/EXP-002/v1.1/protocol_freeze.md) · [实施审查](experiments/EXP-002/v1.1/implementation_audit.md) · [交接](experiments/EXP-002/v1.1/engineering/report.md) |
| TASK-035 | EXP-002 v1.1 单机六卡派发、机上资格、盲态选档与三种子运行 | Codex | IN_REVIEW | 首次启动后 28 小时 | [扩展档修订](experiments/EXP-002/v1.1/runs/RUN-002/execution_amendment.md) · [首轮派发](experiments/EXP-002/v1.1/runs/RUN-001/dispatch.json) · [平台回执](experiments/EXP-002/v1.1/runs/RUN-001/logs/platform_receipts.json) · [三种子原始报告](experiments/EXP-002/v1.1/runs/RUN-002/report.md) |
| TASK-036 | 1.7B / 14B 滚动断点、分片 Gram 与 Windows 归档脚本 | Codex | IN_REVIEW | 本地工程准备 | [脚本与验收](experiments/EXP-003/engineering/README.md) |
| TASK-037 | 双卡 910B2 工程加速实测、1.7B 单机六卡和 14B 双机各四卡规划 | Codex | IN_PROGRESS | 工程验证 | [双卡记录](experiments/EXP-003/engineering/ascend-pair/report.md) · [规模规划](experiments/EXP-003/engineering/scale_plan.md) |
| TASK-038 | 核验 0.6B 成果、全量回传 Windows 并校验归档 | Codex | DONE | 2026-12-16 | [源端清单与复算说明](experiments/EXP-002/v1.1/runs/RUN-002/verification/archive/README.md) · [全量回执](experiments/EXP-002/v1.1/runs/RUN-002/verification/archive/final_verified.json) · `D:\Score_centring\` |
| TASK-039 | 1.7B 单机六卡真机验收，与 TASK-038 并行 | Codex | IN_REVIEW | 2026-12-16 | [真机报告](experiments/EXP-003/engineering/ascend-pair/runs/20261216/report.md) · [后续一步验证](experiments/EXP-003/engineering/ascend-pair/runs/20261216/check_restart17.json) |
| TASK-040 | 对照提案 V2 复核 0.6B 机制及后续规模实验必要性 | Codex + Human | IN_REVIEW | 研究者决定 | [研究决策备忘](experiments/EXP-002/v1.1/runs/RUN-002/research_decision.md) · [探索性分解](experiments/EXP-002/v1.1/runs/RUN-002/verification/mechanism_check.json) |
| TASK-041 | EXP-002 v1.1 RUN-002 独立结果审查、配对重抽复算和训练记录核验 | GPT | DONE | 2026-12-16 | [独立结果审查](experiments/EXP-002/v1.1/runs/RUN-002/result_audit.md) · [复核入口](experiments/EXP-002/v1.1/runs/RUN-002/verification/replay_audit.py) |
| TASK-042 | 对照提案 V2 及有限组留一理论，查重并评估 ICML 贡献边界 | GPT + Codex | IN_REVIEW | 研究者决定 | [理论查重](literature_notes/novelty_audit.md) · [条件与锐界](experiments/EXP-002/v1.1/review/identification.md) · [数学审查](experiments/EXP-002/v1.1/review/math_review.md) |
| TASK-043 | 复核原始候选、完善理论并用 0.6B 现有证据比较研究路线 | GPT + Codex | DONE | 2026-12-16 | [研究者决策材料](experiments/EXP-002/v1.1/review/decision_brief.md) · [会议版](experiments/EXP-002/v1.1/review/decision_brief.pdf) |
| TASK-044 | 路线一的 ICML 理论贡献、反例和独立快照验证协议设计 | GPT + Codex | IN_REVIEW | 研究者复审 | [ICML 评估](experiments/EXP-002/v1.2/icml_assessment.md) · [访问机制草案](experiments/EXP-002/v1.2/protocol_draft.md) · [数学审查](experiments/EXP-002/v1.2/access_review.md) · [非均匀推导](experiments/EXP-002/v1.2/nonuniform.md) |
| TASK-045 | 盘点焕新持久盘并按研究者批准的 A 至 E 组清理工程中间文件 | Codex + Human | DONE | 2026-12-16 | [审批与核验](experiments/EXP-003/engineering/storage/cleanup_20261216.md) · [逐文件清单](experiments/EXP-003/engineering/storage/cleanup_20261216.csv) · [执行回执](experiments/EXP-003/engineering/storage/release_20261216.json) |
| TASK-046 | 路线一的可恢复性证明、最接近文献、0.6B 归档证据和规模决策 | Codex + Human | DONE | 2026-12-16 23:00 北京时间 | [理论与训练决策包](experiments/EXP-002/v1.2/decision_brief.md) · [独立审阅](experiments/EXP-002/v1.2/adversarial_review.md) · Human 选择固定快照验证 |
| TASK-047 | 0.6B A32 固定快照七类接口全参数恢复验证 | Codex + GPT | IN_REVIEW | 研究者复审 | [冻结协议](experiments/EXP-002/v1.2/protocol_freeze.md) · [运行记录](experiments/EXP-002/v1.2/runs/RUN-001/report.md) · [终态审查](experiments/EXP-002/v1.2/runs/RUN-001/result_audit.md) · [复核入口](experiments/EXP-002/v1.2/verification/replay_run.py) |
| TASK-048 | 追溯 Ptail 与 TOP32 的原始收据、作者实现差异和非零奖励真机反向 | Codex + GPT | IN_REVIEW | 2026-12-17 | [比例尾复核](experiments/EXP-002/v1.2/verification/tail_review.md) · [45 题直接反向汇总](experiments/EXP-002/v1.2/verification/tail-replay/direct_summary.json) |
| TASK-049 | 单机六卡理论与实验安排、ICML 2027 日程及 14B 决策点 | Codex + Human | IN_REVIEW | 2026-12-17 | [研究排期](experiments/EXP-002/v1.2/icml_roadmap.md) · [研究设计](experiments/EXP-002/v1.2/theory_plan.md) · [有限消息](experiments/EXP-002/v1.2/winner_channel.md) · [12 字节组合编码](experiments/EXP-002/v1.2/conditional_packet.md) |
| TASK-050 | 受限接口恢复风险的独立反证、文献边界和 1.7B 研究决策 | Codex + GPT + Human | IN_REVIEW | 2026-12-18 | [理论交接](experiments/EXP-002/v1.3/theory_review.md) · [文献](literature_notes/restricted-recovery/) |
| TASK-051 | 0.6B A32 六卡开发试验、96 位可逆计数、完整参数反向与恢复 | Codex + GPT | IN_REVIEW | 2026-12-18 | [v1.4报告](experiments/EXP-002/v1.4/report.md) · [RUN-003证据](experiments/EXP-002/v1.4/engineering/run003_evidence.tar.gz) · [独立统计](experiments/EXP-002/v1.4/engineering/run003_extract/verify003/) |
| TASK-052 | 单机六卡 24 小时排期、理论判据和 1.7B A32 训练决策 | Codex + Human | IN_REVIEW | 2026-12-18 | [24 小时研究与实验安排](experiments/EXP-002/v1.3/research_window_24h.md) · [理论稳健性](experiments/EXP-002/v1.4/theory/robustness.md) · [阶段进展](experiments/EXP-002/v1.4/engineering/progress_report_20261218.md) |
| TASK-053 | Qwen3-1.7B 单机六卡恢复核验与 A 臂三种子各 32 步全参数正式训练 | Codex + GPT | IN_PROGRESS | 2026-12-19 | [v1.5 冻结协议](experiments/EXP-002/v1.5/protocol_freeze.md) · [工程门禁](experiments/EXP-002/v1.5/engineering/gate_freeze.json) |
| TASK-054 | Qwen3-1.7B A32 固定轨迹 C23 与 MC6 完整参数复验和结果核查 | Codex + GPT | IN_PROGRESS | 2026-12-19 | [确认与停止规则](experiments/EXP-002/v1.5/protocol_freeze.md) |
| TASK-055 | 受限接口、可逆容量、Gram 可识别性和条件风险的联合边界 | GPT + Codex | IN_REVIEW | 2026-12-19 | [联合论证与数据复算](experiments/EXP-002/v1.5/theory/joint_boundary.md) · [双包反例与证明](experiments/EXP-002/v1.5/theory/packet_boundary.md) · [形式化补充](experiments/EXP-002/v1.5/theory/packet_boundary_formal.md) · [有限精度界](experiments/EXP-002/v1.5/theory/finite_precision_bound.md) · [精确证书](experiments/EXP-002/v1.5/theory/packet_boundary.json) · [接口定义](experiments/EXP-002/v1.5/theory/interface_definition.md) · [独立接口审查](experiments/EXP-002/v1.5/theory/independent_review_packet.md) · [独立接口最终复审](experiments/EXP-002/v1.5/theory/independent_review_packet_final.md) · [独立 Gram 审查](experiments/EXP-002/v1.5/theory/independent_review_gram.md) · [闭环状态](experiments/EXP-002/v1.5/theory/closure_status.md) · [R5失败分析](experiments/EXP-002/v1.5/engineering/r5_failure_analysis.md) |

| TASK-056 | ICML Theory 动笔前材料、证明和近邻核对、统计图表、复现核验与 14B 候选设计 | Codex + GPT + Human | IN_PROGRESS | 2026-12-20 | [交接入口](writing/pre_submission/README.md) · [独立核查](writing/reviews/) |
| TASK-057 | EXP-002 v1.5 R16b 三种子固定轨迹最终审计、Gram/Bootstrap 汇总与结果归档 | Codex + GPT | DONE | 2026-12-20 | [最终报告](experiments/EXP-002/v1.5/report.md) · [统计汇总](experiments/EXP-002/v1.5/summary.json) · [独立审计](experiments/EXP-002/v1.5/verification/result_audit_r16b.md) |
| TASK-058 | EXP-003 v0.3 Qwen3-14B 三种子 A32 正式训练、恢复验证与归档 | Codex + GPT | IN_PROGRESS | 三种子终态 | [执行冻结](experiments/EXP-003/v0.3/dispatch/execution_freeze.md) · [运行清单](experiments/EXP-003/v0.3/runs/RUN-001/run_manifest.json) · [运行报告](experiments/EXP-003/v0.3/runs/RUN-001/report.md) |
| TASK-059 | 1.7B R16b 回传 Windows，核验训练原件、归档成员与本地副本，回收冗余空间 | Codex | IN_PROGRESS | 14B 后续检查点写入前 | [核验记录](experiments/EXP-003/v0.3/verification/backup17.md) · [核验程序](experiments/EXP-003/v0.3/verification/verify_backup17.py) |
| TASK-060 | ICML 2027 英文稿 0.5 和中文审阅稿，MC 降噪上限与固定轨迹验证 | Human + Codex | IN_REVIEW | 作者通读 | [中文审阅稿](writing/paper_zh.pdf) · [中文源码](writing/paper_zh.tex) · [英文稿](writing/paper.pdf) · [英文源码](writing/paper.tex) · [文献](references/bibliography.bib) · [会议规范](writing/venue_profile.md) · [叙事决策](writing/decisions.md) · [修订对照](writing/revision_plan.md) · [蓝图与主张证据矩阵](writing/blueprint.md) · [审查记录](writing/research_audit.md) |
| TASK-061 | ICML Figure 1 采样出票机与跳伞示意 | Codex + Human | IN_REVIEW | 作者审图 | [中文图](writing/figures/figure_1_descent_zh.pdf) · [英文图](writing/figures/figure_1_descent.pdf) · [合成脚本](writing/figures/figure_1_redraws.py) |
| TASK-062 | 接入 Figure 1，审阅双语引言，衔接方法与信息下界 | Human + Codex | IN_REVIEW | 作者分节审阅 | [中文稿](writing/paper_zh.pdf) · [英文稿](writing/paper.pdf) · [核对记录](writing/research_audit.md) |
| TASK-063 | 审阅双语稿 §2–4 的方法叙事，核对方差下界与有限消息构造 | Human + Codex | IN_REVIEW | 作者分节审阅 | [中文方法](writing/paper_zh.tex#L104) · [英文方法](writing/paper.tex#L74) · [修订对照](writing/revision_plan.md#d12) · [局部核对](writing/research_audit.md#d12) · [决策](writing/decisions.md#d12) |
| TASK-064 | 核对 D13-A 计数与解码，接入双语 §4.1 的 Figure 2 | Human + Codex | IN_REVIEW | 作者审图 | [中文图](writing/figures/figure_2_packet_zh.pdf) · [英文图](writing/figures/figure_2_packet.pdf) · [绘图脚本](writing/figures/figure_2_packet.py) · [核对记录](writing/research_audit.md#d13) · [修订对照](writing/revision_plan.md#d13) |
| TASK-065 | 核对 SC 原文与本项目的对照，设计 §6 实验图和 §7 硬件局限 | Codex + Human | IN_REVIEW | 作者确认实验范围 | [实验提案](writing/revision_plan.md#d14) · [证据核对](writing/research_audit.md#d14) · [中文图样](writing/figures/figure_3_reconstruction_zh.pdf) · [英文图样](writing/figures/figure_3_reconstruction.pdf) |
| TASK-066 | 核验 D 盘两档实验与 14B 在跑任务，改写双语实验篇，列出补测依据 | Codex + Human | IN_REVIEW | 分节审阅 | [审阅记录](writing/research_audit.md#d15) · [中英文改稿](writing/revision_plan.md#d15) |
| TASK-067 | EXP-003 v0.5 原始 14B 权重直接测量 D14-A 六项对照，三种子任务 | Codex + GPT | IN_PROGRESS | 72 题封存及独立复核 | [直接检验协议](experiments/EXP-003/v0.5/protocol_freeze.md) · [执行冻结](experiments/EXP-003/v0.5/dispatch/execution_freeze.md) · [运行清单](experiments/EXP-003/v0.5/runs/RUN-001/run_manifest.json) |
| TASK-068 | 三任务派发后核对 D 盘备份、清理已取消的旧 14B A 臂及已备份的实验存储 | Codex | IN_PROGRESS | 远端可用空间核验 | [审查与清理收据](experiments/EXP-003/v0.5/verification/) |
| TASK-069 | 核对双语 LaTeX 引文，收齐本稿引用原文并验证离线编译 | Codex | IN_REVIEW | 作者审阅 | [16 篇文献索引](references/cited_papers.html) · [BibTeX](references/bibliography.bib) · [英文稿](writing/paper.pdf#page=9) · [中文稿](writing/paper_zh.pdf#page=13) · [构建记录](writing/research_audit.md#d18) |
| TASK-070 | 图 2 的固定消息预算与计数合并图，去内部术语并重绘右侧容量边界 | Codex + Human | IN_REVIEW | D20 作者审图 | [中文图](writing/figures/figure_2_packet_zh.pdf) · [英文图](writing/figures/figure_2_packet.pdf) · [绘图脚本](writing/figures/figure_2_packet.py) · [审阅记录](writing/research_audit.md#d20) |
| TASK-071 | EXP-003 v0.6 Qwen3-14B nested conditional redraws, paired Gram and automatic finalization | Codex + GPT | IN_PROGRESS | 72 groups | [Protocol](experiments/EXP-003/v0.6/protocol_freeze.md) |
| TASK-072 | D22-C 实际训练意义补强 R1–R4 | Codex + GPT | DONE | 三种子四步共 36 次更新，正式记录通过独立审查 | [逐题](experiments/EXP-002/v1.7/runs/RUN-001/r1/result_audit.md) · [首步](experiments/EXP-002/v1.7/runs/RUN-001/r2/result_audit.md) · [轨迹和成本](experiments/EXP-002/v1.7/runs/RUN-001/r34/result_audit.md) |
| TASK-073 | EXP-004 v0.1 Qwen3-14B 16 步端到端 reward 与短程训练轨迹验证 | GPT + Codex + Human | TODO | 先完成一更新真机 pilot，再执行三种子 16 步冻结实验 | experiments/EXP-004/v0.1/protocol_freeze.md · experiments/EXP-004/v0.1/decision.md |
| TASK-074 | D22-C 计时异常复测、168 组采样重放与 D 盘恢复核验 | Codex + GPT | IN_PROGRESS | 复查 S1 第四步、两种精度下的差异和 39 个检查点 | [计时脚本](experiments/EXP-002/v1.7/verification/replay_optimizer.py) · [采样重放](experiments/EXP-002/v1.7/verification/replay_receipts.py) |

## 当前状态

- TASK-072 的主要指标为相对全词表参考臂的参数轨迹平方距离。第四步合并降幅 37.477%，三个种子方向一致。第四步独立评估正确数分别为全词表 50/96、普通六抽 48/96、条件重抽 43/96。现有证据仅支持固定行为策略下的短程轨迹改善。成本受主机优化器耗时波动影响，详见 [R3–R4 独立审查](experiments/EXP-002/v1.7/runs/RUN-001/r34/result_audit.md)。

- 2026-12-19 北京时间，研究者批准追加最多 120 卡时，仅用于 TASK-053/054 三份 1.7B A32 快照和固定轨迹确认。生效点为原窗口截止。R16b 三个双卡任务均已产生首步更新和恢复重放收据。TASK-056 以 1.7B 条件假设筹备文稿，结果随真实证据和独立审查更新。14B 仅准备候选方案。[资源修订](experiments/EXP-002/v1.5/formal/execution_amendment_r16b.md)

- 2026-12-17 13:07 北京时间，TASK-049 提交候选证明、合成反例、12 字节六抽计数码、455 道候选题与六卡排期。规划期两名辅助研究者。下一版实验等待研究者选定范围、独立审查和新冻结。[研究设计](experiments/EXP-002/v1.2/theory_plan.md) · [预算](experiments/EXP-002/v1.2/scale_budget.md)

- 2026-12-18 00:19 北京时间，TASK-050 完成独立理论反证、查重和 v1.3 交接。exact-q 二元一次零风险反例否决 v1.2 broad minimax 下界，C23/MC6 residual-count PSD 恒等式保留为安全主线。TASK-051 在实现审查和 C23 接入完整 learner 前暂停，未启动六卡全参数反向或 1.7B 全程微调。[阶段报告](experiments/EXP-002/v1.3/report.md)

- 2026-12-18 20:30 北京时间，TASK-051 的 v1.4 RUN-006 工程门禁完成。单机六卡物理设备为 0,1,4,5,6,7，逻辑 seed 对为 0,1 / 2,3 / 4,5。三组 smoke 全参数 12 方向反向、独立新进程 replay、JAX CPU 收据、Gram、码字和 144 次 VJP 均通过。独立归档审查 COMPLETE，归档 SHA-256 为 `dfd862a5c39f57e51b62665d070df0b808316d53ac449c843f853d372e175721`。24 题开发尚未启动，等待训练任务的六卡资源。[RUN-006报告](experiments/EXP-002/v1.4/verification/replay006/report.md) · [独立实现签发](experiments/EXP-002/v1.4/verification/implementation_release_audit.md)

- 2026-12-18 20:35 北京时间，TASK-052 理论收口。固定 C23 通道的条件 UMVU、容量、Gram 风险恒等式和有限精度反例已用精确枚举复核。跨随机支持的多包总层数非充分反例保留为非冻结理论对照。1.7B arm17 的 checkpoint 内容篡改故障已复现并修复到 9/9 本地测试通过，新的 arm17 release 尚未重新发布或真机验收，故 1.7B 仍 BLOCKED。[理论附录](experiments/EXP-002/v1.4/theory/robustness.md) · [arm17审查](experiments/EXP-002/v1.4/engineering/arm17/engineering_review.md)

- 2026-12-18 22:44 北京时间，TASK-051 v1.4 RUN-003 完成。24/24 开发组、192 条回答、49,126 个有效 token 和 432 次全参数 VJP 通过远端独立 checker。C23 相对 MC6 等种子降幅 30.0944%，95% Bootstrap 区间 24.3003%–37.2395%，DC23 路径一致。运行状态 COMPLETE，结果提交 IN_REVIEW，未执行多步参数更新。[最终报告](experiments/EXP-002/v1.4/report.md)

- 2026-12-17 11:37 北京时间，TASK-048 全部 45 道混合题完成六方向直接全参数反向。Ptail 与固定作者损失 TOP32 相对同路径单抽 MC 的描述性 MSE 降幅为 50.61% 和 99.9547%。直接 TOP32 残差为旧理想路径的 2.787 倍。原确认仍为 93/96。[核查与适用范围](experiments/EXP-002/v1.2/verification/tail_review.md)

- 2026-12-17 07:41 北京时间，TASK-047 达到原时限，正式结果 PARTIAL。确认 93/96 题，作者题号 509–511 缺少完整收据，509 的中断轨迹已保存。两份完整种子的 G 增益均负，正向必要条件无法满足。完整区间与全体数值误差界未决。[下一窗口建议](experiments/EXP-002/v1.2/next_window.md)

- 2026-12-17 05:33 北京时间，TASK-047 已回传并独立核对 102 题、816 条回答和 1,122 条风险。第三个种子的 40 份收据已封存。确认集完成 78/96，G 对 MC 的误差降幅为 −23.09%，三种子方向一致。主终点仍待完整确认。[阶段审查](experiments/EXP-002/v1.2/verification/audit_102.md)

- 2026-12-17 02:32 北京时间，TASK-047 首批归档 50 题。独立程序复核 400 个回答、550 行风险和全部已存载荷，收据一致。校准 24 题的单位系数 G 相对 MC 增加 17.64% 均方误差。确认集尚未齐备。六卡按冻结配置执行，原窗口截至 07:41:27。[数值边界](experiments/EXP-002/v1.2/verification/numerical_review.md) · [校准机制审查](experiments/EXP-002/v1.2/verification/geometry_review.md)

- 2026-12-16 18:40 北京时间，研究者要求多代理推进路线一，今晚提交 0.6B 新设计与 1.7B 独立验证的选择依据。沿用研究者对真机运行的单独批准要求。

- 2026-12-16 TASK-038 归档验收通过。3,551 个文件及五个映射在 D 盘复查一致。3,317 份轻量证据重新实读匹配 SHA-256。其余 234 份检查点核对既有 SHA-256 回执和文件标识，其中 192 份正式状态另经 [CPU 验证](experiments/EXP-002/v1.1/runs/RUN-002/verification/archive/weight_verification.json)。[上次清理回执](experiments/EXP-002/v1.1/runs/RUN-002/verification/archive/release_receipt.json)记录的文件已从后续盘点中扣除。

- 2026-12-16 14:51 北京时间，研究者选择路线一，要求先判断 ICML 贡献是否充分。本次授权范围为理论分析、已有数据核对和下一版协议设计。真机补测、从头重训及扩大模型规模各待研究者批准。
- 2026-12-16 15:00 北京时间，研究决策包完成。路线一为 ICML Theory 候选但当前 NOT_READY。0.6B 同方案从头重跑优先级低，1.7B 和 14B 暂缓。新增定理、查重、反方审查和访问机制草案已归档，真机补测仍需单独批准。
- 2026-12-16 20:47 北京时间，路线一理论、有限词表证书、动态码本边界、0.6B 归档证据和内部 3/6 Weak reject 审阅完成。建议先做 0.6B 固定快照恢复诊断，再决定 1.7B。1.7B 训练和 0.6B 新训练仍未启动。

- 2026-12-16 TASK-043 提交研究者。比较四条路线，核对已归档的原始构想和七项探索猜想。A32 同点普通与中心分数组二阶矩比 6.35，106 道混合题有 4 道样本排序翻转。新增统计与理论属于事后分析。研究者决定是否进入独立快照补测。加入[尺度对照](experiments/EXP-002/v1.1/review/scale_sensitivity.md)，十份回执及 192 个逐题记录通过[一键复核](experiments/EXP-002/v1.1/review/verify_packet.py)。
- 2026-12-16 TASK-041 的独立统计与来源审查通过。复判 10,752 条回答、重建 1,572 行汇总与 5,000 次配对重抽。两个独立脚本从仓库内 2,973 个源记录复算，输出与各自回执一致。H3/H4 未过筛选。图销毁告警及 BF16 端到端误差仍待核实。[复算说明](experiments/EXP-002/v1.1/runs/RUN-002/verification/archive/README.md)
- TASK-010 完成四篇全文核对。TASK-042 建议保留 ICML 目标，向研究者提交有限组风险判据及边界。独立数学审查有条件通过。保持原方案结案，研究方向及新增实验待研究者决定。[查重与决策](literature_notes/novelty_audit.md)

- 2026-12-16 TASK-038 和 TASK-039 并行执行。清理 8 个模型别名后，确认 8 个目标与独立 Qwen3.5-9B 均在。全量回传和 SHA-256 核对中。1.7B 三组双卡均完成双臂单步更新、重放和普通模式 Gram。另用工程题核对重启后的第二步共 71,463 个有效 token，三对梯度和状态摘要均与连续运行一致。[六卡报告](experiments/EXP-003/engineering/ascend-pair/runs/20261216/report.md) · [任务准备](experiments/EXP-003/engineering/ascend-pair/task17_template.json)
- TASK-039 另补同标签重试、种子进度不齐和写盘中断恢复。Windows CPU 小张量连续对照到第三步，工程目录 63 项测试全部通过。新增入口限定三步工程题。六卡第三步和平台自动重试演练待实机验证。[入口](experiments/EXP-003/engineering/ascend-pair/rolling_six17.py) · [故障回归](experiments/EXP-003/engineering/test_rolling_six17.py)

- 2026-12-16 04:56:49 TASK-035 运行 COMPLETE。192 份权重源端摘要、393 项指标和 5,000 次题组重抽复核通过。H3、H4 未满足筛选条件。TASK-040 建议暂停扩模和同方案重跑，研究者决策待办。[远端核验](experiments/EXP-002/v1.1/runs/RUN-002/verification/remote_verification.json) · [Windows 复算](experiments/EXP-002/v1.1/runs/RUN-002/verification/effects_check.json)

- 2026-12-15 TASK-036 完成 Windows 本地工程准备。1.7B 单分片、14B 六分片的小型 Qwen3 样例和两进程断点、Gram、归档恢复等 52 项测试通过。正式模型接线、910B2 与焕新传输仍待验收。[脚本及容量测算](experiments/EXP-003/engineering/README.md) · [测试日志](experiments/EXP-003/engineering/windows_tests.log)

- 2026-12-15 08:38:30 TASK-035 扩展档进入正式训练。九项工程收据通过复核，三种子均已完成首组 A/B 双臂反向。六卡截止北京时间 12 月 16 日 12:36:31。窗口从首次派发控制器记录计起。[冻结](experiments/EXP-002/v1.1/runs/RUN-002/execution_freeze.json) · [焕新回执](experiments/EXP-002/v1.1/runs/RUN-002/logs/platform_receipt.json) · [首组记录](experiments/EXP-002/v1.1/runs/RUN-002/logs/first_groups.log)

- 2026-12-15 TASK-035 首轮六卡验收完成后于 01:55 经盲态选档触发预算停止。研究者批准延长并指定扩展档。RUN-002 在独立目录复用经复核的验收证据，开启平台高优先级与 20 次断点重试。

- 2026-12-14 TASK-035 Human 批准下发。焕新首个任务遇到命令转义错误，第二个任务暴露主机物理编号不连续的问题。独立复审通过 `7317a42`，第三个任务 22:32:04 开始运行。六张 910B2 实测对应三对进程，数值门禁从 22:32:27 开始。预算窗口为 12 月 14 日 22:30 至 15 日 18:30。[增量审查](experiments/EXP-002/v1.1/runs/RUN-001/implementation_audit.md)

- 2026-12-14 TASK-034 单机六卡部署代码独立审查通过。Linux 73/73，四卡环境三种子跨进程恢复第 2 步，双卡切片已测普通与详细 Gram。重启 test 后复验部署包、命令及 343 份证据。六卡现场资格和一次性选档交由焕新训练任务，研究者派发指令待定。北京时间 12 月 14 日 22:30 至 15 日 18:30，120 卡时。[六卡修订](experiments/EXP-002/v1.1/six_card_amendment.md) · [派发清单](experiments/EXP-002/v1.1/dispatch.json) · [工程报告](experiments/EXP-002/v1.1/engineering/report.md)

- 2026-12-14 TASK-033 已提交末轮四卡方案审查。Qwen3-0.6B 三种子各 32 步，标准档 144 道独立留出题，盲态计时充足时 192 道。开跑时由 test 交给焕新训练任务，单实例 4×910B2、80 核、960 GB。输入、分区和合成代数检查通过，整题实测、单机入口、实现审查和执行冻结待完成。训练任务尚未提交。[方案](experiments/EXP-002/v1.1/spec_v1_1.md) · [训练任务](experiments/EXP-002/v1.1/training_job.md) · [预算](experiments/EXP-002/v1.1/budget.csv)

- 2026-12-14 TASK-032 已交研究者审查。EXP-002 v1.0 拟用四卡对 0.6B 做三种子 32 步 A/B 配对全参微调，主检验为同题多回答的方差排序。待批准新版协议与档位，未开跑。TASK-031 单独提供加速实测。[理论与反例](experiments/EXP-002/v1.0/theory.md) · [时钟交接](experiments/EXP-002/v1.0/budget.md) · [1.7B 和 14B 决策](experiments/EXP-002/v1.0/next_stage.md)

- 2026-12-14 TASK-029 暂停，状态为 BLOCKED，等待研究者安排全量窗口。EXP-002 v0.6 为 PARTIAL。14:44 两端协调器按要求退出，0.6B 三种子累计 11 步、22 次臂更新、704 条响应，完整条件 0/6。第 8 步正式检查点尚未产生。单机四卡建议只涉及工程验证，后续运行需重新冻结设备与命令。[工程结论](experiments/EXP-002/v0.6/engineering/optimization_report_20261214.md) · [停机报告](experiments/EXP-002/v0.6/report.md) · [停机包](experiments/EXP-002/v0.6/logs/formal_stopped_20261214.tar.gz) · [复算入口](experiments/EXP-002/v0.6/engineering/verify_formal_progress.py)

### 历史进展

- 2026-12-14 TASK-029 保持 IN_PROGRESS。EXP-002 v0.6 为 `PARTIAL`。北京时间 2026 年 12 月 14 日 13:57:12 双机通过联合恢复门禁，14:06 开始正式六条件预实验。14:18:04 首批快照已核验 0.6B 三个种子的各一次配对更新，累计 3/384 个排程步、0/6 条件。EXP-003 等待完整统计和独立审查。实现与数据摘要、设备利用率、异步收据故障修复及预算测算见[优化报告](experiments/EXP-002/v0.6/engineering/optimization_report_20261214.md)、[联合门禁复核](experiments/EXP-002/v0.6/gates_review_20261214.md)和[正式冻结](experiments/EXP-002/v0.6/execution_freeze_20261214.json)。

- 2026-12-14 TASK-029 双机恢复入口通过独立复审。Windows 解包 31 项及完整历史补充 4 项通过。实际中止现场、隔离更新与恢复、八卡整步耗时待窗口内核验。[恢复审查与操作步骤](experiments/EXP-002/v0.6/recovery_audit.md)

- 2026-12-14 北京时间，研究者因紧急任务中止双机隔离 SGD 与恢复。TASK-029 保留 PARTIAL 实验记录，正式训练 0/6。12 月 14 日 08:00 至 12 月 15 日 14:00 连续 30 小时用于预实验和训练优化，合计上限 240 卡时。原 D 确认集 512 条，初始概率、满长反向与奖励证据已归档。中止后现场、恢复结果与八卡吞吐待实机核验。TASK-030 已独立复核资源测算，论文实验另列 1,344 卡时及最多 200 卡时追加额度，准入与正式样本量待决。[时间表及条件预算](experiments/EXP-003/compute_budget.md) · [恢复检查](experiments/EXP-002/v0.6/engineering/inspect_recovery.py)

- 2026-12-13 22:45 北京时间，TASK-029 保持 IN_PROGRESS。双模型完成 D 的 512 条一次独立确认、三臂 1,024 位置反向及四个真实混合组的六个梯度检查。独立复核通过。双机已进入隔离 SGD 和恢复，训练完成 0/6。EXP-002 v0.6 为 PARTIAL，暂缓进入 EXP-003。[决策报告](experiments/EXP-002/v0.6/report.md) · [审查增补](experiments/EXP-002/v0.6/result_audit.md)

- 2026-12-13 TASK-029 已部署双机门禁与自动接续。g01 留存原始停机，g02 的 32 项概率和三臂短梯度复核通过。满长反向和独立确认进度见[运行报告](experiments/EXP-002/v0.6/report.md)及[工程对照](experiments/EXP-002/v0.6/engineering/measurements.md)。
- 2026-12-13 Human 批准 TASK-028 的三项调整。最后一轮 v0.6 已完成协议冻结，进入实现。
- 2026-12-13 TASK-028 已复算 D 的逐题信号和空批停机风险。建议 v0.6 仅做一轮 D 确认与六条件梯度诊断。省略提示消融、连续四批零优势停机与 EXP-003 准入标准待研究者审定。提案见[门槛复核](experiments/EXP-002/pilot-review/decision.md)，v0.5 保留 BLOCKED。
- 2026-12-13 TASK-027 完成 20,000 道作者题的逐题核验、八卡筛选与独立结果审查。D 条件下 0.6B 和 1.7B 分别正确 29/256、144/256，混合组 15/32、20/32。按采样前冻结的模型与条件判定单位，0.6B 两个零分对照格阻止晋级。确认集尚未采样，正式训练 0/6，H1–H4 待测。继续验证 D 涉及停止条件的研究决策。[判定记录](experiments/EXP-002/v0.5/logs/screen_decision.json)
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
- Human 要求正式训练必须等待速度优化。TASK-019 已取消，远端首轮运行保留为 `PARTIAL`，共完成 5 个更新步骤和 46 个 rollout group；所有响应奖励为零，参数未发生更新。服务器工作目录、日志和 checkpoint 现场均保留。
- TASK-020 正在执行。采样同步优化提交 `67c802616e9da565fa2bb2ab711cc3735c7272f1` 通过独立 GPT 代码审查；0.8B 固定首组两轮重放完全匹配，平均总耗时从 89.4872 秒降至 88.1892 秒，速度比为 1.0147。服务器原始结果位于 `exp002-sync-benchmark.F8rPZh6w/benchmark.json` 和 `benchmark.log`，待复制归档到本地优化记录。
- 当前评估发现 Transformers 的 Qwen3 Next 快路径因缺少 `flash-linear-attention` 与 `causal-conv1d` 回退到 PyTorch 实现。`torch_npu` 提供递归 gated-delta-rule 原生算子。已在专用 vLLM 环境核对到 `vllm-ascend 0.11.0rc1`，当前可见的 `0.22.1rc1` 包目录没有 Qwen3.5 注册；后端适配仍待验证。
- 2026-12-12 EXP-002 概率对齐诊断仍未通过 `2e-6` 门禁，训练未启动。固定前缀下 vLLM 与 HF 整段前向在位置 0 的最大概率坐标差为 `0.02677149`，采样行和误差为 `8.07e-7`；HF cached/full 路径在位置 1 首次于 `layer_0` 分叉，最大概率差为 `0.00022608`，后续最大达到 `0.03069851`。强制 recurrent GDN 未消除偏差。causal-conv prefill 与逐 token decode 独立测试逐元素相等，最大误差 `0.0`。逐层诊断脚本、固定前缀 vLLM/HF 脚本和原始日志保存在 `experiments/EXP-002/diagnostic_report.md`、`optimization/tests/diagnose_*.py` 与 `diagnostic_logs/`。后续需定位 vLLM-Ascend GDN prefill 与 HF FLA 路径差异，再重跑完整门禁。
- 2026-12-12 backend 对照发现 HF SDPA 将位置 0 最大差降至 `0.00381098`，但整段最大仍为 `0.02237734`（位置 2），仍高于门禁。逐位置 Top-10 多数完全一致但概率质量不同，详见本地 `diagnostic_logs/diagnose_vllm_teacher_forced_sdpa_topk.log`。
- 2026-12-12 三路径 SDPA 分解发现，位置 2 的 vLLM/HF-cached 差为 `0.00052246`，HF-cached/HF-full 差为 `0.02289981`；位置 4 的 vLLM/HF-cached 与 HF-cached/HF-full 分别为 `0.03921166` 与 `0.03016770`。诊断记录在 `diagnostic_logs/diagnose_vllm_cached_sdpa.log`，定位重点转为 GDN cache 更新/状态布局与增量/full 路径一致性。
- 2026-12-12 已取回 EXP-002 首轮停止记录，运行状态为 `PARTIAL`。0.8B 第一个种子完成 5/64 步，第 6 步收集 6/8 组。46 组共 368 条响应，奖励全零，两臂权重变化均为零。详见 [停止记录](experiments/EXP-002/runs/launch_verification/attempt_020c9cf/stopped/outcome.json)。
- 2026-12-12 EXP-003 的 Qwen3-0.6B-Base 和 1.7B-Base 单序列缓存重放预检通过 2e-6 概率门禁，最大误差 1.3113e-6。覆盖 13 个固定前缀、8 和 32 token 生成及同种子重放。批量长序列、完整参数方差与正式训练仍待验证。[预检报告](experiments/EXP-003/preflight/runs/RUN-002/report.md)
- 2026-12-12 TASK-023 四组双卡并行预检脚本进入复审。Windows 已复算 22000 道题并用模拟输出测试概率、梯度、奖励、恢复的阶段接续，CPU 实测单步 SGD 与检查点恢复。等待 Human 换机通知后核对八卡环境、实测各门禁。TASK-022 正式训练进度 0/6。[八卡运行说明](experiments/EXP-002/v0.3/8card_runbook.md)
- 2026-12-12 TASK-024 已按 Human 要求并存单机 8 卡和双机各 4 卡两个入口。双机采用共享目录、各节点本地设备 0 至 3，分别负责 0.6B 和 1.7B。Windows 两进程模拟通过，实际共享挂载与四卡逻辑映射待换机后核验。[两套部署说明](experiments/EXP-002/v0.3/8card_runbook.md)
- 2026-12-13 Human 指定两容器各四卡及 Qwen3-0.6B / 1.7B 后训练权重。v0.3 Base 训练分支停止，保留历史脚本和题库。TASK-025 通过独立本地审查与双容器实机检查。两个 ZIP 共校验 237699 个文件，两模型各自四卡在单个验证提示词上的首步概率哈希一致。完整门禁和正式训练另见 TASK-026，训练进度 0/6。[部署报告](experiments/EXP-002/v0.4/report.md)
