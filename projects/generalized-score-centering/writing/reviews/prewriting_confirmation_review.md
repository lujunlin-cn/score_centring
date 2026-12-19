# EXP-002 v1.5 1.7B confirmation pre-writing review

日期：2026-12-19

范围：`experiments/EXP-002/v1.5/diagnostics`、`analysis`、冻结协议、R16 fast-path 修订和已有 0.6B 归档。此次复核没有登录平台，没有修改 v1.5 代码，也没有把任何 1.7B 结果视为已完成。

## 结论

**1.7B confirmation gate 仍为 BLOCKED / ASSUMED_PENDING_RESULT_AUDIT。** 工作区没有三种子 R16 原始收据、完整 confirmation rows 或独立 `result_audit.md`。因此论文只能保留条件化表述。

已有 Python 3.11 复算通过了 `analysis/tests` 的 17 项测试和 `diagnostics` 的 7 项测试。测试覆盖统计和 CPU adapter 组件，没有覆盖真实 R16 checkpoint 目录到 confirmation controller 的端到端调用。

## P0 硬阻断

### A32 加载参数仍错位

`controller17.run_seed` 当前调用 `load_a32_learner(release, checkpoint, 1)`。函数签名是 `load_a32_learner(checkpoint, seed, device)`。静态绑定结果是：`checkpoint=release`、`seed=checkpoint`、`device=1`。这会在真实运行中把 release 目录当作 checkpoint，并使 seed 变成路径对象。

应改成 `load_a32_learner(checkpoint, seed, 1)`，然后用一个真实的 R16 seed smoke 运行验证。

### 确认读取器和 R16 训练产物的 checkpoint schema 不一致

`diagnostics/checkpoint17.py` 要求 `checkpoint_manifest.json`、`checkpoints/initial.json`、`checkpoints/step_08.json` 至 `step_32.json` 和 `step_32_<hash>/A.pt`。`formal/r5/r5.py` 产生的是根目录 `recovery_step_01.json`、`checkpoint_08.json` 至 `checkpoint_32.json`，以及 `checkpoints/step_08_A.pt` 至 `step_32_A.pt`。即使参数错位修正，确认读取器也不能直接读取 R16 formal A32 输出。

需要明确一个适配层，或者将 R16 输出格式冻结为确认读取器实际检查的格式。适配层必须保留原始文件、哈希、metadata、训练日志链和恢复证据，不能只复制权重文件。

## P1 控制器 fail-open 或运行错误

### 常数奖励组复用上一个组的 `result`

`controller17.run_seed` 只在混合奖励组进入 `result = run_group(...)`。随后每个组都写入 `result.get("coefficients", [])`。当第一个组是常数奖励时，`result` 未定义，控制器抛出 `UnboundLocalError`。当常数奖励组前面已有混合组时，它会把前一组的 coefficients 写入当前组。后续 `stats17._check_metadata` 会拒绝这条行，或者在未重新验证的情况下留下错误收据。

每个循环必须先构造该组自己的 `coefficients`。常数奖励组应保存零 Gram、零系数或协议明确的空值，并在写入前调用 `stats17.validate_row`。

### 已有分组恢复时不重放 packet 内容

如果 `group_XXX.json` 已存在，控制器只验证行和当前 trace hash，并检查 `packets.json` 存在。它跳过 `encode_parts` 和 `packet_receipt_matches`。因此一个存在但被替换的 packet 目录可以在重启时被接受，原始二进制和当前行为行之间没有再次核对。

恢复分支应重新编码当前 `parts`，验证 lengths、audit、每个 wire 的长度和 SHA-256，并核对已保存 packet bytes。重启还应验证当前组的 row、trace、packet receipt 和 Gram 之间的完整绑定。

### 运行期限和冻结哈希没有实际门禁

控制器定义了 `DEADLINE`，但 launcher 没有把 `--deadline` 传给控制器。`GSC_V15_FREEZE` 只被 launcher 要求存在，控制器没有把它与执行冻结文件或实际 release hash 比较。截止时间、release revision、依赖版本和执行冻结因此不能由 confirmation receipt 独立证明。

launcher 应传入冻结的绝对 deadline，并把 execution freeze hash、release hash、checkpoint manifest hash 和依赖版本写入 identity。控制器需要拒绝缺少或不匹配的绑定。

## P1 统计和证据完整性缺口

### 可交换语义 ID 仍可通过统计分析

`stats17._check_metadata` 根据 `(seed, index)` 推导 `split_index`，但没有把 `semantic_id` 与冻结 manifest 的具体题目绑定。将前两题的 semantic IDs 交换，完整 144 行仍可得到 `PASS_PRIMARY`。真正的独立审查必须读取 manifest、trace 的 question、prompt 和 semantic ID，并逐行核对。

### 缺少系数和成本字段仍可通过

`_check_metadata` 只在行包含 `coefficients` 时检查系数。`_check_costs` 对 `auxiliary_calls`、`serialization_s` 和多个 extra cost 也允许缺失。完整合成数据删除 coefficients、auxiliary calls、conditional resamples、wire bytes、audit replica bytes、audit JSON bytes 和 serialization time 后，当前 analyzer 仍返回 `PASS_PRIMARY`。这不满足 v1.5 对完整 numerical receipts 和成本账本的要求。

confirmation phase 应要求所有冻结字段存在，只有协议明确允许的常数奖励零梯度字段才能使用显式空值。缺失字段应返回 `PARTIAL` 或直接拒绝，不能静默作为可用结果。

### 统计边界已有修复，但需要冻结测试

此前的 `_gains` 使用 `1 - candidate / baseline`，会把精确的 5% 计算成 `0.050000000000001245` 并触发 `PASS_PRIMARY`。当前代码改用 `(baseline - candidate) / baseline`，并加入 `PRIMARY_BOUNDARY_EPS = 1e-12`。合成 PSD Gram 反例现在返回 `UNRESOLVED`，这是正确方向。该反例应进入正式回归测试，并在协议中记录边界的精确判定规则。

## 可复算诊断

只读复核脚本：`writing/reviews/prewriting_confirmation_check.py`

运行命令：

```text
py -3.11 -B projects/generalized-score-centering/writing/reviews/prewriting_confirmation_check.py
```

脚本完成以下检查：

- 从 Git 归档的 `v0.5/logs/dataset.tar.gz` 重建 author_test[761:905]，并核对冻结 semantic-ID digest。
- 静态绑定 `controller17` 的 checkpoint 和 packet 调用参数。
- 用真实 v1.4 RUN-003 归档独立复算 0.6B 的 C23/MC6 和 DC23/DMC6 降幅。
- 构造精确 5% 的 PSD Gram，检查 bootstrap index digest 和 gate 判定。
- 构造两条路径方向略有扰动的例子，检查路径一致性门禁。
- 交换 semantic IDs、删除证据字段和删除最后一题，记录当前 analyzer 的放行或 PARTIAL 行为。

当前复算摘要：

| 情形 | 当前结果 | 预期审查含义 |
|---|---|---|
| 精确 5% 边界 | `UNRESOLVED` | 不应因浮点舍入晋级 |
| 两数值路径幅度差异 | `UNRESOLVED` | 路径证据不能静默合并 |
| 交换前两题 semantic ID | `PASS_PRIMARY` | 仍暴露 manifest 绑定缺口 |
| 删除系数和成本收据 | `PASS_PRIMARY` | 仍暴露完整性缺口 |
| 缺少最后一题 | `PARTIAL`, no bootstrap | 覆盖门禁正常工作 |

## 通过条件

在论文把 1.7B 从条件化状态改成事实性结果前，需要至少完成：

1. 修正 A32 调用参数并解决 R16 checkpoint schema 适配。
2. 用真实 NPU R16 smoke 证明 fast learner 的非零、有限梯度和 checkpoint 恢复。
3. 修正常数奖励组的 coefficients 作用域，并为每组调用 row validation。
4. 恢复路径重新核对 trace、packet bytes、packet receipt、Gram 和 row 的哈希链。
5. 绑定并审查冻结 manifest、question、prompt、semantic ID、split index 和 trace。
6. 要求 confirmation rows 的所有冻结字段存在，缺失字段停在 `PARTIAL` 或 `BLOCKED`。
7. 保存三种子完整训练和 confirmation 原始收据、R16 release/checkpoint identity、bootstrap 和独立 `result_audit.md`。

## 研究结论边界

当前没有可审计的 1.7B 实验结果。即使上述 gate 后续全部通过，结果也只能支持固定 Qwen3-1.7B A32 轨迹上的 C23/MC6 梯度恢复误差比较。它不能单独支持一般训练收益、跨任务泛化或多步 SC 训练优越性。

# Post-fix status (2026-12-19)

The original review below identified fail-open cases in the pre-fix confirmation reader. The Codex patch now rejects the reproduced cases locally. The fix is recorded in `experiments/EXP-002/v1.5/formal/execution_amendment_r16b.md` and still requires GPT Result Audit on real R16 receipts.

- frozen manifest digest and semantic-ID order are required for confirmation rows
- coefficients and all cost fields are required
- constant-reward groups emit explicit zero Gram and coefficients
- packet receipt replay receives and validates the frozen lengths
- strict 5% lower-CI boundary is fail-closed

The R16 confirmation reader must still be switched to the R16 checkpoint selector before any real confirmation run. This review does not approve a scientific result.

