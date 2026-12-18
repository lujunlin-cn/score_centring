# EXP-002 v1.3 RUN-002 — Approved 24-hour window preflight

**状态：PARTIAL**

## 已完成

- 通过 `hx doctor` 恢复常用 Chrome 会话。远端实例为 `dl-498b8f9679563a3282887d38768de58a-0`，六张可见 Ascend 910B2 为物理卡 `0,1,4,5,6,7`，无训练进程，剩余空间约 1.214 TB。
- 将 v1.3 代码同步到独立远端目录 `/root/work/filestorage/hajimi2026/exp002-v13-dev-20261218`。同步前执行了 `--dry-run`，随后按相同筛选条件上传，没有覆盖 v1.2 历史目录。
- 本地和远端 v1.3 测试均为 10/10 通过。远端 C23 压力测试 1,000/1,000 通过，exact-q Fraction 反例通过。
- 0.6B 真实模型 C23 engineering smoke 成功，退出码为 0。它验证 596,049,920 参数的有限、非零 synthetic VJP，不提供奖励或正式方差结论。
- 1.7B 单步可行性成功，退出码为 0。参数量 1,720,574,976，loss 和梯度范数有限非零。该任务没有执行优化器更新。
- exact-q 理论措辞已收窄为“连续精确概率接口下的无条件推广不成立”，不再声称否定定理 A 的可数模式前提。

## 尚未完成

- 0.6B 24 道开发题的全参数梯度、完整 Gram、5,000 次 Bootstrap 和恢复链尚未运行。
- GPT 独立实现审查尚未签发，因此没有建立新的 Execution Freeze，也没有启动正式开发实验。
- 1.7B 多步训练未启动。

## 停止原因

本次窗口严格保留正式门禁。Smoke 和单步可行性不能替代正式实验，理论边界修正也不能代替独立审查。

## 原始证据

见 `run_manifest.json`、`logs/`、`remote_job/`、`remote_job_17/` 和 `verification/`。

## 当前服务状态

在网页控制台确认 `test` 环境已经运行并占用六张卡，但嵌入式 Jupyter iframe 返回 404，hx doctor 返回 HTTP 503。该服务故障只阻止后续远端同步，不改变已归档的成功 smoke 和回归结果。恢复前没有重复提交任务。

## 恢复后的远端回归

Jupyter 服务恢复后，hardened C23、失败闭 runner/statistics、输入边界和随机流测试已按 dry-run 预览后同步。远端回归通过 12 项测试、exact-q 边界和 1,000 行压力测试。`input13.py`、`job13.py`、`stats13.py` 通过编译，runner 只返回 DRY_RUN 和 `UNPACKAGED_DEVELOPMENT_TREE`，没有产生科学 row。

最终预检任务成功，六张可见卡均无运行进程，AI Core 为 0%。

`stats13` 的合成接口测试已在本地和远端通过，覆盖 COMPLETE 汇总、5,000 次 Bootstrap 元数据和非空 sensitivity 输出。该测试只验证统计器，不产生真实实验结论。
- C23 now exposes a deterministic semantic group-key derivation helper. Local and remote regression passed 14 tests plus 1,000 stress cases.
