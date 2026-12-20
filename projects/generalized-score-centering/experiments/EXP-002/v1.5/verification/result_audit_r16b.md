# GPT Result Audit — EXP-002 v1.5 R16b

日期：2026-12-20  
审查角色：GPT 独立结果审查  
审查对象：R16b 三个 Qwen3-1.7B A 臂训练 seed、严格 R16 checkpoint 收据、144 题固定轨迹确认及其完整统计分析

## 审查结论

**EXP-002 v1.5 R16b：COMPLETE（范围受限）。**

训练收据、固定轨迹确认、严格 loader、Gram 恒等式、Bootstrap 和成本分析均已完成。结果支持冻结的 Qwen3-1.7B R16b 快照在受限 packet 接口下的固定轨迹风险比较。结果不支持一般多步 Score Centering 训练收益、跨任务泛化或真实 LLM 训练优越性。

## 审查输入

- 冻结协议：`protocol_freeze.md`
- R16b 修订：`formal/execution_amendment_r16b.md`
- 严格读取器：`diagnostics/r16_checkpoint.py`
- 统计器：`analysis/stats17.py`
- 训练代码提交：`cdf51c1787a0580b70654e93f20a30cd140222e7`
- 发布包 SHA-256：`eb4a4578a2da2b567094ef5c7a04a2d1621a43663adf071cc70764c632004daa`
- 最终分析目录：`/root/work/filestorage/ckpt/exp002-v16-r16b-confirm-final-analysis/`
- 本地聚合证据：`confirmation_results.csv`、`metrics.csv`、`diagnostics_gram.csv`、`costs.csv`、`bootstrap.csv`、`sensitivity.csv`、`worst.csv`、`summary.json`
- 严格审计输出：`verification/strict_loader_audit.json`

本审查没有修改原始训练收据、固定轨迹 group 文件或冻结协议。

## 训练收据审计

三个 seed 均由 `r16_checkpoint.audit_r16` 严格读取并返回 `COMPLETE`。每个 seed 均满足 32 steps、256 groups、2,048 responses、08/16/24/32 四个检查点、`complete.json`、新进程重载、首步重放和有限性检查。

| Seed | Correct | Positive rate | Mixed groups | Valid tokens | Recovery / restart / replay |
|---|---:|---:|---:|---:|---|
| 2026121401 | 976 | 0.4765625 | 139 | 1,081,005 | true / true / true |
| 2026121402 | 995 | 0.48583984375 | 138 | 1,053,987 | true / true / true |
| 2026121403 | 914 | 0.4462890625 | 123 | 1,103,842 | true / true / true |

三个 seed 共同绑定 Qwen3-1.7B、EXP-002/v1.5、R16b、执行 SHA `cdf51c1787a0580b70654e93f20a30cd140222e7`，且 `nonfinite=false`、`empty_streak_final=0`。训练收据审计判定 **PASS**。该判定只涵盖快照生成和恢复完整性，不替代固定轨迹风险分析。

## 固定轨迹确认审计

严格 loader 输出为 `COMPLETE`，并核对：

- 144/144 confirmation rows，三个 seed 各 48/48。
- 576/576 identity checks。
- 三个 seed 的 `complete.json` 均存在且有效。
- 5,000 次 PCG64 bootstrap，索引 SHA-256 为 `58e2edd34dd7aca51a6912807c08bee21b22265e65ee6cb999a5a5b7e587d72f`。
- 5,000/5,000 resamples 有效，invalid resamples 为 0。
- 两条数值路径均为 `PASS_PRIMARY`，`path_flip=false`，没有统计门禁理由。
- 固定轨迹确认总 valid response tokens 为 595,199。

本地文件独立核对结果如下：

- `confirmation_results.csv`：144 行，按 seed 为 48/48/48。
- `diagnostics_gram.csv`：576 行。
- `bootstrap.csv`：5,000 行。
- `sensitivity.csv`：441 行。
- `costs.csv`：144 行。
- `worst.csv`：15 行。
- 严格审计文件中列出的 9 个聚合文件 SHA-256 全部匹配。
- 分析和 checkpoint 单元测试为 17 passed、11 subtests passed。

`diagnostics_gram.csv` 的二进制浮点恒等式残差最大绝对值为 `9.313225746154785e-10`。严格统计器先在归档的 binary64 inner products 上使用 Fraction 检查恒等式，再记录浮点显示残差。没有发现 Gram 非对称、负特征值、非有限值、重复题组或缺失题组。

## 主要统计结果

### C23 vs MC6

- Gain：`0.45310804467798843`，即 45.31%。
- 95% CI：`[0.42981465424735443, 0.4755094922901083]`，即 [42.98%, 47.55%]。
- Seed gains：`[0.45253498194074654, 0.4559010775353806, 0.44901912139315375]`。
- Leave-one-seed gains：`[0.4540105965519367, 0.45201282688831956, 0.45359635098349654]`。
- Leave-one-group range：`[0.4487602454833104, 0.4588782769255711]`。

### DC23 vs DMC6

- Gain：`0.4562501354165326`，即 45.63%。
- 95% CI：`[0.4328037007022336, 0.4788075011554118]`，即 [43.28%, 47.88%]。
- Seed gains：`[0.4565715710128833, 0.45762671574436375, 0.4507789617682819]`。
- Leave-one-seed gains：`[0.455742781725487, 0.45571177511713784, 0.45690364340237377]`。
- Leave-one-group range：`[0.45153392231617595, 0.46180782385434205]`。

### MC6 vs Ptail

- Gain：`0.986765724941235`。
- 95% CI：`[0.9835956950107371, 0.9891415356151555]`。
- Bootstrap valid：5,000，invalid：0。

两条主路径的下界均高于冻结的 5% 描述性目标，三个 seed 估计均为正，删除任一种子或一个题组后收益仍为正。因此固定轨迹主门禁为 **PASS_PRIMARY**。

## 成本审计

总 valid tokens 为 595,199。单 replica 的 payload totals 为：

- L0 full-row equivalent：361,728,621,056 bytes。
- MC6：7,142,388 bytes。
- Ptail：7,142,388 bytes。
- C23：7,142,388 bytes。
- TOP32：152,370,944 bytes。

`costs.csv` 同时保留 calls、wire bytes、audit replica bytes、audit JSON bytes、serialization time、sampling time 和 Gram time。成本字段来自每个 sealed group，不是事后估算。

## 平台异常处理

S1 曾出现 `/usr/sbin/sshd: No such file or directory`。该警告之后仍产生完整 R16 preflight、更新、检查点、恢复和 complete 收据，严格 loader 没有发现收据断裂，因此将其记录为基础设施警告，不判为科学失败。

确认阶段早期 smoke 曾遇到系统 Python 的 JAX/NumPy C-API 组合问题。最终归档使用隔离的 JAX runtime，最终 144 组 sealed receipts 已通过严格 loader 和完整统计器。早期 smoke 失败没有被混入最终结果，也没有用 smoke 结果替代正式确认。

## 对照审稿意见的判断

“固定轨迹确认不能证明多步训练收益”的意见在证据范围上成立。它不构成阻止本实验完成的理由，因为 v1.5 的冻结问题本来就是受限接口下的固定轨迹恢复风险。当前结果可以支持固定轨迹风险边界的跨 seed 复验，但不能写成 Score Centering 已经改善真实 LLM 训练。

## 进入 EXP-003 / 14B 的决定条件

本审查认为 EXP-002 v1.5 的既定门禁已经完成，**可以进入一个新的人类批准的 EXP-003/14B protocol freeze**。这不是自动批准 14B 训练。下一实验必须重新冻结模型、数据、packet 接口、种子、指标、成功/停止标准、代码 SHA 和资源预算。

14B 结果即使复现当前固定轨迹边界，也只能扩展到新的模型规模和冻结接口。若要声称一般多步 Score Centering 训练收益，仍需单独的 matched SC/A 训练实验及独立 Result Audit。

## 最终判定表

| 项目 | 判定 |
|---|---|
| R16b 三 seed 训练收据 | PASS |
| R16b A32 检查点与恢复 | PASS |
| 144 题固定轨迹确认 | PASS_PRIMARY |
| Gram 对称性、PSD 与恒等式 | PASS |
| Bootstrap、敏感性和最差题组分析 | PASS |
| 成本字段和审计副本 | PASS |
| EXP-002 v1.5 总体 | **COMPLETE，范围受限** |
| 14B / EXP-003 | 可进入新的人类批准协议冻结 |
