# GPT Result Audit — EXP-002 v1.5 R16b

日期：2026-12-19  
审查角色：GPT 独立结果审查子线程  
审查范围：R16b 三个 Qwen3-1.7B A 臂训练任务、严格 R16 checkpoint 收据、固定轨迹确认入口的可执行性

## 审查输入

- 冻结协议：`protocol_freeze.md`
- R16b 修订：`formal/execution_amendment_r16b.md`
- 严格读取器：`diagnostics/r16_checkpoint.py`
- 统计器：`analysis/stats17.py`
- 训练发布包：`/root/work/hajimi2026/releases/gsc-v16-r16-formal2`
- 发布包 SHA-256：`eb4a4578a2da2b567094ef5c7a04a2d1621a43663adf071cc70764c632004daa`
- 训练代码提交：`cdf51c1787a0580b70654e93f20a30cd140222e7`
- 本地原始 JSON/log 备份：`D:\Score_centring\exp002-v16-r16b\raw\exp002-v16-r16b\Qwen3-1.7B`
- 远端完整训练备份：`/root/work/filestorage/backups/exp002-v16-r16b-20261219.tar`

本审查没有修改训练原始收据，也没有把平台任务状态直接当作科研结果。

## 训练收据审计

三个 seed 均由 `r16_checkpoint.audit_r16` 在远端直接读取并返回 `COMPLETE`。每个 seed 均满足 32 steps、256 groups、2048 responses、四个检查点、`complete.json`、首步新进程重载、首步重放和有限性检查。

| Seed | Correct | Positive rate | Mixed groups | Valid tokens | Recovery / restart / replay | A32 SHA-256 前缀 |
|---|---:|---:|---:|---:|---|---|
| 2026121401 | 976 | 0.4765625 | 139 | 1,081,005 | true / true / true | `dbd75baa` |
| 2026121402 | 995 | 0.48583984375 | 138 | 1,053,987 | true / true / true | `af3ad2c5` |
| 2026121403 | 914 | 0.4462890625 | 123 | 1,103,842 | true / true / true | `6eaffdf3` |

共同绑定项如下。

- Model：Qwen3-1.7B
- Protocol：EXP-002/v1.5
- Execution SHA：`cdf51c1787a0580b70654e93f20a30cd140222e7`
- Release revision：R16
- Steps：32
- Groups：256 per seed
- Responses：2048 per seed
- `nonfinite=false`
- `empty_streak_final=0`
- 每个 seed 都有 `checkpoint_08/16/24/32.json`

训练阶段结论为 **PASS**。它证明了三条 R16b A 臂训练轨迹和断点恢复收据满足冻结的工程完整性门禁。它没有测量 C23、MC6 或其他方法的固定轨迹梯度风险。

## 平台与基础设施异常

S1 日志包含 `/usr/sbin/sshd: No such file or directory`。该警告之后仍写出了完整 R16 preflight、更新、检查点、恢复和 complete 收据，严格读取器没有发现由此产生的收据断裂。因此将其记录为基础设施警告，不将其解释成科学失败。

固定轨迹 smoke 在第一个 group 完成 packet 写入后触发了 `wires14` 的 JAX 子进程依赖问题。系统 Python 的 NumPy 1.26 与 JAX 0.4.38/`ml_dtypes` 组合发生 C-API 不兼容。随后建立了隔离的 `jaxvenv`，其中 JAX 0.7.2 和 NumPy 2.2.6 可用，`wires14.py --jax` 的直接 wrapper 检查成功。由于 test Shell 的 WebSocket 在后续重新连接时返回 `.../null`，尚未完成带 wrapper 的完整一组 VJP smoke。该问题属于确认执行环境阻塞，不能被记为确认通过，也不能被写成理论反例。

## 固定轨迹确认状态

确认阶段尚未产生可审计的三 seed、144 题完整 `confirmation rows`、12×12 full-parameter Gram 汇总或 5,000 次 bootstrap。因此以下项目仍为 `PENDING`。

- 144 题固定轨迹逐题收据
- 两条数值路径的 Gram 恒等式
- C23 vs MC6 主比较
- DC23 vs DMC6 对照
- 5,000 次 PCG64 bootstrap 和 95% CI
- 删除一题、删除一种子和最差五题敏感性
- 确认阶段的完整成本字段

R16b 训练成功不能替代这些确认结果。当前 EXP-002 v1.5 的总体科研状态是 **PARTIAL**，更精确地说是 `TRAINING_COMPLETE_CONFIRMATION_BLOCKED`。

## 对照审稿意见的独立判断

已有审稿意见指出 1.7B 固定轨迹结果不能证明多步训练收益。该意见在证据范围上成立，但不能阻止当前研究继续完成固定轨迹确认。v1.5 的明确问题是受限接口下的固定轨迹恢复风险，A32 训练只生成待测快照。只要论文把训练快照、固定轨迹风险和多步学习收益分开，1.7B 仍有明确的跨模型复验价值。

另一方面，不能因为三个训练任务都显示平台“成功”就宣称 1.7B confirmation gate 通过。确认入口曾存在旧 loader、旧路径和缺失上游模块问题。当前代码已修正 loader 参数和 R16b 路径，并绑定 `measure14`、`measure12` 和作者上游模块。真实 smoke 仍需先证明 JAX 隔离 wrapper 从 controller 子进程可用。

## 进入 EXP-003 / 14B 的建议

基于当前证据，不建议在固定轨迹确认尚未完成前派发 14B。原因是确认阶段是 v1.5 预先冻结的主要科学门禁，省略它会把跨模型主张变成选择性报告。

一旦三 seed 144 题确认满足冻结的 `PASS_PRIMARY` 条件并完成独立审计，可以把 14B 作为新的 EXP-003 固定轨迹规模复验。14B 仍需要 Human 批准新的 protocol freeze。即使 14B 通过，也只能支持跨规模固定轨迹边界，不能单独支持一般多步 Score Centering 训练收益。

## 审查结论

| 项目 | 判定 |
|---|---|
| R16b 三 seed 训练收据 | PASS |
| R16b A32 检查点与恢复 | PASS |
| 训练阶段科学结果 | PASS，范围限 snapshot generation |
| 144 题固定轨迹确认 | BLOCKED / PENDING |
| EXP-002 v1.5 总体 | PARTIAL |
| 14B / EXP-003 dispatch | 暂缓，等待确认门禁和新 freeze |

