# EXP-002 v0.4 RUN-001 分段梯度累加复审

2026-12-13（北京时间） · GPT 独立实现审查

**可以按 v0.4 继续真机重测。** 本次修正将实际梯度和独立对照按相同时间区间求导后分别累加全参数向量，保留原三步样本、系数、分母、正范数要求和 `0.015625` 阈值。新增八步对照覆盖每段两个位置。原 `run001-g01` 结论仍为 `BLOCKED`。新尝试需独立记录代码 SHA、门禁日志及结果。[原始失败审计](gradient_audit.md)

## 实现核对

相对 `94ff361` 的工作区快照，以下为 SHA-256 前 12 位。

- `objective.py` `f6786e2f6cef` 保留完整 KV 计算图，按 `m=min(4,T)` 和 `floor(iT/m)` 分段。各段清空模型梯度，最后一段之前保留历史图，逐参数以 FP32 累加。缓存和独立前缀分别构图，B 臂分别用 logits 恒等式和独立 log-probability 公式。[目标实现](../../code/objective.py)
- `gradient_gate.py` `60f4cee7902f` 在 `T=3,8` 逐臂比较累计总向量，按 `‖g_prefix−g_cached‖₂ / ‖g_cached‖₂` 判定，0.6B 另验初始 A/B 等价。1.7B 原轨迹在第 6、8 个位置出现分叉，八步检查提供非抵消样本。全长 1024 步也使用分段反向。[梯度门禁](../../code/gradient_gate.py)
- `reward_gate.py` `e0366c3772f8` 通过 `accumulate_group` 复用同一反向路径，按各微批最大有效长度划段并逐条掩码。`recovery_gate.py` `5ba6e188fb9d` 按八组有效 token 总数归一一次，更新量比较前后 FP32 master，恢复预检仍要求有效更新。`policy.py` `9b1e0bb7ed38` 在 `load` 内加载 NPU 扩展。[奖励](../../code/reward_gate.py) · [恢复](../../code/recovery_gate.py) · [模型](../../code/policy.py)

## 证据和待验项

- 作业 `j-3861e7128f64f76dbd1e815b2c04` 的脚本与归档索引摘要通过核验，三步 q 哈希符合原失败归档。两模型 A 的逐位置累加相对差均为 0，0.6B B 为 `5.02e-16`，A/B 为 `1.19e-15`。探针逐位置重建整图，并以独立前缀范数为其前缀比较分母。两侧所报范数相等。正式重测代码复用同一图且以缓存范数为分母，仍须单独执行。[探针](reduction_probe.py) · [日志](reduction-probe/j-3861e7128f64f76dbd1e815b2c04/stdout.log)
- Windows Python 3.11、PyTorch 2.5.1+cu121，`unittest discover -s code -p 'test_*re*.py' -v` 的 21 项通过。独立遍历 `T=1…1024`，每个位置恰好覆盖一次。本地 Transformers 4.53.2 缓存迭代返回两项，直接运行 `replay` 在三项解包处失败。原 NPU 归档环境使用 5.5.4。本地改用内存三项缓存替身和两参数 BF16 模型，测试长度 3、8、9 和不等长掩码。两臂的短测分块、全长分块、关闭检查点及 `accumulate_group` 结果逐元素一致，独立前缀最大相对差 `0.004977`。此项覆盖合成模型上的累加逻辑。
- 复测验收须核对原三步 q 哈希、八步实际采样 ID 和两份短测逐张量记录。当前 `sample_case` 自动比对 q 哈希限于 1024 步，调度汇总的 `verify_gradients` 读取三步及全长文件，八步门禁由子进程执行。归档审计应另核 `*_short_8.json` 与 `summary.json` 的 `short_8`。正式训练仍需实际全长反向、峰值 HBM、奖励、SGD 和恢复门禁及 Execution Freeze。[汇总检查](../../code/preflight_8card.py)
