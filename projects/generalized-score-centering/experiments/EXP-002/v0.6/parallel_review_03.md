# EXP-002 v0.6 双机并行实现独立增量审查 03

2026-12-14，北京时间。独立 GPT Implementation Audit。输入为 [v0.6 协议](spec_v0_6.md)、[第二次审查](parallel_review_02.md)及两个 Git 提交的原生对象。

**审查结论为 FAIL，候选 819cc78 在检查点间中断恢复时会互相等待。** 建议修复下列问题后以新提交复审并重新冻结。审查适用于指定候选，尚无正式训练与 Result Audit 结论。

## 阻断问题及独立复现

[paired_training.py 第 232–240 行](engineering/paired_training.py#L232) 在已有 `logs/update_XX.json` 的情况下，发布者 A 和接收者 B 同时执行 `pair.wait(path, notified=True)`。两个进程各自等待对方对这份规范日志的提示。本轮唯一负责公告该路径的 A 要到下一行 `pair.commit` 才会写入提示。恢复轮次使用新目录和新 `published.log`，故上轮更新已落盘也无法解除等待。正式默认超时 1,200 秒，超时后双方联停。典型触发条件是 step 1–7 已发布日志，但 step 8 检查点尚未提交，或第八步日志已发布、检查点在写入中中断。已有整八步检查点的复测绕过了残留更新，无法覆盖该场景。

独立测试直接从 `819cc78` Git 对象提取 Pair、update、read、publish、manifest_io 和摘要函数，使用两个 CPU 线程、一个临时日志目录和两套全新轮次目录。替代设备峰值、时钟和 SGD 返回值，保留原始发布、比较、等待和失败传播控制流。超时缩短到 0.42 秒。输入为种子 2026121102、步号 1、一个混合组、八个计数 1，两臂均为有限非零梯度。

1. 首轮发布成功，两个线程返回相同的规范日志 SHA-256。
2. 保留原始日志，分别新建 A、B 收据目录，以相同输入重放本步。实际得到 `Missing paired receipt update_01.json` 和 `Partner failed while waiting for update_01.json`。两个新提示文件均缺少规范路径摘要，旧日志摘要保持一致。
3. 仅在内存中将已有日志分支改为下方表达式，再以相同输入复测。两轮发布摘要均相同。第三轮把 B 的范数从 2 改为 5，A 触发 `Replay mismatch`，B 捕获失败并停止，原始日志摘要相同。

```python
committed = read(path) if pair.arm == pair.publisher else pair.wait(path, notified=True)
```

建议把此场景加入 [test_paired_training.py](engineering/test_paired_training.py)。发布者直接读取已有日志的时间与峰值字段，随后继续走 `pair.commit` 对所有科学字段做字节级重放比较，成功才重新公告。新轮次应从既有检查点恢复上一段历史，以原排程重放其后已写出的更新。需覆盖恢复时两臂的结果不一致、旧日志损坏及只写出单臂检查点等失败路径。

## 对照、故障与发布范围

- 组级 token、完整 FP32 q、长度、奖励和优势仍通过原双机收据及摘要校验。`_notify` 在原子发布成功后写入绝对路径摘要并 fsync。读取方仅认可完整换行提示，并继续读取原始 JSON、复核值和摘要。失败提示在同轮优先于普通收据。旧轮次依靠独立目录隔离。发起端和接收端须使用相同绝对路径。
- 训练异常经过 Pair.guard 发布 failure.json 并追加失败提示。未启用通知的直接等待、其他目录的首次查找、心跳和诊断收据仍受底层文件系统可见性影响。本次本地测试仅验证收据控制流。NFS 双机真实延迟需单独实测。
- 测试替身已指向 paired_distributions。Windows、Python 3.11 运行 `test_paired_training`、`test_probe_paired_step`、`test_adapted_diagnostics`、`test_parallel_diagnostics`、`test_large_training` 和 `test_parallel_freeze` 共 55 项，全部通过，用时 32.389 秒。上述额外恢复用例独立失败。
- 基点 `81d93da7e035cad1fe4b5ae0217d161dc44fd7fb`，候选 `819cc78f330ee3c0f5178aed2c7cca2159c8f23a`。从 Git blob 重建 114 项发布清单，候选 `release.json` SHA-256 为 `2233abd565580b1f825b7ecfca1b5f5cfefbd22f2c8e78c4944f84e6765bf6a1`。107 个 Python 模块均通过静态编译及本地依赖检查。工作树按 LF 规范化后匹配审阅文件。

| 增量文件 | 内容 SHA-256 |
|---|---|
| code/paired_training.py | 2233554c54b30afd5d4766d7d6e0c3ed4302f0b17fd5e82076aeba0b2cece34b |
| code/test_adapted_diagnostics.py | af4aa7d9792cb13663441bbf2e1b1b8dda4206f4e1a0332ea260b2710d361971 |
| code/test_paired_training.py | c318f3e03d1cdf0908e08ba1f13a01717000cbf84455b8d350c453f2bdc5e9d0 |
