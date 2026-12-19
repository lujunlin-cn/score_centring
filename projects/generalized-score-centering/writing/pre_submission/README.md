# Pre-submission preparation package

本目录收口论文动笔前的准备工作。它把已经审查的数学结论、固定轨迹证据、文献边界、审稿风险、14B执行协议和可复现入口放在一起，不替代实验原始归档，也不把未完成的 R16 任务写成完成结果。

## 当前状态

- EXP-001 数学预实验：`COMPLETE`，见 `experiments/EXP-001/result_audit.md`。
- 0.6B RUN-003 固定轨迹证据：`PASS`，结论限于固定快照、固定支持和固定梯度映射，见 `experiments/EXP-002/v1.4/verification/result_audit_run003.md`。
- TASK-055 理论：`PASS with scope restrictions`，论文级状态仍为 `REVISION / IN_REVIEW`，见 `experiments/EXP-002/v1.5/theory/closure_status.md`。
- 1.7B R16：本包按“通过预设门禁”的条件化假设整理论文准备材料。真实三种子收据必须由独立结果审查读取并签发后，才能把条件化状态改成已验证状态。
- 14B：尚未执行。本目录提供冻结前协议、预算接口、停止标准和归档布局。

## 文件索引

- `paper_outline.md` 论文结构和每节证据入口。
- `theory_statement.md` 可进入论文的定理、范围、不能宣称的内容。
- `claim_evidence_matrix.csv` 主张到证据、审查状态和风险的逐项映射。
- `experimental_evidence.md` 当前实验事实、统计口径和 1.7B 条件化汇总。
- `reviewer_risk_register.md` ICML 审稿风险及对应补证动作。
- `14b_execution_protocol.md` 14B 正式实验前的冻结协议草案。
- `reproducibility_manifest.json` 代码、协议、数据和结果入口的哈希清单。
- `figure_manifest.md` 现有图表和论文图表待补项。
- `submission_checklist.md` ICML 2027 投稿前的行政与匿名化核对。
- `decision_gate.md` 1.7B 和 14B 的决策门禁。
- `scripts/validate_pre_submission.py` 本地一键检查脚本。

## 使用方式

```powershell
python -B writing/pre_submission/scripts/validate_pre_submission.py
```

脚本只验证文件存在性、JSON/CSV 可读性、关键协议字段、理论测试和审查状态。它不会下载模型、启动训练或改写原始实验。
