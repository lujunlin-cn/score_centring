# Generalized Score Centering — Research Package V1.2

本项目研究训练与推理分布失配下的 Score Centering、跨 token 协方差和完整梯度方差。实验进度以 [任务表](tasks.md) 与各次运行归档为准。

## 当前状态

- 2026-12-20，EXP-002 v1.5 R16b 的 Qwen3-1.7B 三种子固定轨迹确认已完成 144/144 题组。严格 loader、576 项 Gram 恒等式核对和 5,000 次 PCG64 Bootstrap 均通过。C23 相对 MC6 的主路径增益为 45.31%，95% CI 为 42.98%–47.55%；difference 路径增益为 45.63%，95% CI 为 43.28%–47.88%。该结果限定在 R16b 固定轨迹和受限接口风险，不等同于一般多步训练收益。独立 GPT Result Audit 完成前，任务状态保留 IN_REVIEW。[报告](experiments/EXP-002/v1.5/report.md) · [汇总](experiments/EXP-002/v1.5/summary.json) · [审计](experiments/EXP-002/v1.5/verification/result_audit_r16b.md)

- 2026-12-16 研究者决策材料对照原章程、七条猜想与四条后续路线。包含同点分数风险、有限组识别、辅助抽样与跨 token 证据。新增结果为归档后的探索性复算，路线与补测待研究者决定。[会议版 PDF](experiments/EXP-002/v1.1/review/decision_brief.pdf) · [证明和逐题数据入口](experiments/EXP-002/v1.1/review/decision_brief.md)
- EXP-002 v1.1 的 Qwen3-0.6B 扩展档 RUN-002 已于 2026-12-16 完成三种子各 32 步训练和 192 道留出题诊断。独立复算通过，H3 反转 0/3，H4 相对均匀留一改善 0/3。整组效应区间仍包含零和 5% 实用线。[方案](experiments/EXP-002/v1.1/spec_v1_1.md) · [运行报告](experiments/EXP-002/v1.1/runs/RUN-002/report.md) · [独立审查](experiments/EXP-002/v1.1/runs/RUN-002/result_audit.md) · [一键复算](experiments/EXP-002/v1.1/runs/RUN-002/verification/archive/README.md)

- 研究者保留 ICML 目标。理论查重、可识别条件与相同信息下的反例已提交研究者审阅。研究调整与后续验证待决定。[理论查重](literature_notes/novelty_audit.md) · [识别边界](experiments/EXP-002/v1.1/review/identification.md) · [独立数学审查](experiments/EXP-002/v1.1/review/math_review.md)

- 1.7B 单机六卡工程题已验证全参数双臂更新、断点重放和普通模式 Gram。正式实验待研究者批准。[验收报告](experiments/EXP-003/engineering/ascend-pair/runs/20261216/report.md)

- EXP-002 v1.0 是本轮重排前的研究设计。拟用 Qwen3-0.6B 测量同题各条回答之间的梯度协方差，初步选择 1.7B 与 14B 的验证方向。尚未冻结和运行。[交互图与估时](experiments/EXP-002/v1.0/decision.html) · [预实验协议](experiments/EXP-002/v1.0/spec_v1_0.md) · [历史核对](experiments/EXP-002/v1.0/review/record_review.md) · [文献边界](literature_notes/pilot_evidence.md)

- EXP-002 v0.6 为 `PARTIAL`。2026 年 12 月 14 日，双机联合恢复门禁通过。研究者暂停全量预实验，两个协调器均已退出。0.6B 三种子分别完成 3、4、4 步，共 11/384 个排程步、22 次臂更新、704 条唯一训练响应，完整条件 0/6。首个正式检查点在第 8 步。单机四卡待排期，EXP-003 等待完整统计与独立审查。原预算为预实验和调试 240 卡时、EXP-003 1,344 卡时，最多另加 200 卡时。[协议](experiments/EXP-002/v0.6/spec_v0_6.md) · [工程结论与四卡建议](experiments/EXP-002/v0.6/engineering/optimization_report_20261214.md) · [停机报告](experiments/EXP-002/v0.6/report.md) · [运行清单](experiments/EXP-002/v0.6/run_manifest.json) · [原资源预算](experiments/EXP-003/compute_budget.md)
- EXP-002 v0.5 在 8 张 910B2 上完成 2,048 条响应的筛选和 1,000 次题组 Bootstrap。Qwen3-0.6B 在 A、C 两个裸表达式条件各为 0/256，触发联合停止。D 为唯一达到双模型筛选数值门槛的配置。独立确认待执行，正式训练 0/6，状态为 `BLOCKED`。[实验报告](experiments/EXP-002/v0.5/report.md) · [独立审查](experiments/EXP-002/v0.5/result_audit.md)
- `idea.md`：V1.2，已修正数学定义、证明边界和反例数值。
- `research_proposal.md`：V2.0，明确当前只建议 CPU 精确枚举。
- [EXP-001](experiments/EXP-001/result_audit.md) 已完成有限维精确枚举与独立结果审查。
- [EXP-002 v0.4](experiments/EXP-002/v0.4/spec_v0_4.md) `BLOCKED`。Qwen3-0.6B 和 1.7B 后训练权重在两容器共八张 910B2 上通过原提示概率与 1024 token 全参数梯度门禁。两个模型在唯一格式重试中均未达到混合奖励组门槛。正式条件 0/6，H1 至 H4 待验证。[RUN-001 记录](experiments/EXP-002/v0.4/runs/RUN-001/report.md)
- `writing/reviews/gpt_independent_review.md`：本轮独立审查报告。
- `literature_notes/`：文献矩阵与证据锚点。

## 执行边界

EXP-001 的结论限于协议中的有限维命题。Human 已批准执行 EXP-002，四阶段真机门禁和执行冻结通过后依次运行六个种子条件。局部梯度样本分析按探索性结果报告。科研结论以独立结果审查为准。
