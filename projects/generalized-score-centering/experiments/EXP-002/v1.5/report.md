# EXP-002 v1.5 R16b 固定轨迹确认报告

生成时间：2026-12-20T14:10:56.685511+00:00

## 状态

**COMPLETE（确认阶段）**。三个 Seed 均完成 48/48 题组，共 144 题组、1,152 responses。所有组先通过 `stats17.validate_row`，再进入统计汇总。

EXP-002 v1.5 的训练阶段和固定轨迹确认均已完成。是否进入 EXP-003/14B 仍需 Human 依据独立 Result Audit 做最终决策。

## 完整性与门禁

- Seed 2026121401：48/48，正确奖励 198，混合奖励组 29，valid tokens 189,774。
- Seed 2026121402：48/48，正确奖励 207，混合奖励组 30，valid tokens 187,483。
- Seed 2026121403：48/48，正确奖励 166，混合奖励组 26，valid tokens 217,942。
- 总 valid tokens：595,199。
- 12×12 full-parameter Gram identity checks：576。
- 每个 Seed 均存在 `summary.json` 和 `complete.json`。
- 未发现 NaN/Inf、重复 semantic ID、缺失题组、非法成本字段或不一致的 Gram 标签。

## 主要统计结果

- `C23_vs_MC6` gain = 0.453108，95% CI = [0.429815, 0.475509]。
- `DC23_vs_DMC6` gain = 0.456250，95% CI = [0.432804, 0.478808]。
- 两条数值路径均为 `PASS_PRIMARY`，无 path flip。
- 5,000 次 PCG64 bootstrap 全部有效。
- leave-one-seed 和 leave-one-group 敏感性范围均保持正收益。
- `MC6_vs_Ptail` gain = 0.986766，显示单赢家尾部方法的误差风险显著高于 MC6。

## Gram 与风险恒等式

每个题组保留 12×12 完整参数梯度 Gram。统计器对直接路径和 difference path 分别核对

`MSE reduction = squared distance + 2 × cross term`

两条路径均通过。报告中的增益来自完整参数梯度 Gram，不使用 logit-space proxy。

## 成本

原始 L0 full-row equivalent bytes 总计为 361,728,621,056。C23、MC6、Ptail、TOP32 的 payload bytes 分别记录在 `costs.csv` 与 `summary.json`。三种子 elapsed time 和 Gram time 也逐组保留。

## 结论范围

固定轨迹、受限接口、Qwen3-1.7B R16b 快照上，C23 相对 MC6 的风险下降稳定高于冻结的 5% 门槛。该结果支持固定轨迹风险边界主张，并不等同于证明一般多步 Score Centering 训练收益，也不替代更大模型的新协议和 Human 对 EXP-003 的批准。

独立 GPT Result Audit 文件为 `verification/result_audit_r16b.md`。
