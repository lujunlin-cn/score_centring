# EXP-002 v0.6 双机训练恢复独立增量审查 04

2026-12-14，北京时间。独立 GPT Implementation Audit。复核 [审查 03](parallel_review_03.md) 的检查点间更新日志恢复互等问题及故障联停。

**实现审查 PASS。** 适用提交 `6837ca77b7792b6eb24f238f2621007942bcf6eb`，独立重建的 `release.json` SHA-256 为 `24703a9a75d530b985f5525376271272188cb88890ed18243758385029095e64`。上次复现的阻断问题已修复。执行方可按 v0.6 原有门禁和实际双端配置冻结此版本。审查范围为代码与本地恢复行为，正式六条件的结果须另行审查。

## 发布范围与恢复检查

从基点 `819cc78f330ee3c0f5178aed2c7cca2159c8f23a` 和本次提交的 Git blob 分别构建发布清单。各 114 项，含 107 个可编译的 Python 模块。本地工程依赖检查通过，工作树规范化到 LF 后逐项匹配。两个清单仅以下两项内容改变。

| 发布文件 | SHA-256 |
|---|---|
| code/paired_training.py | d936fab00ea47b95828a410a74096f9249d5a2af592c5e6482ae71e6ced05baf |
| code/test_paired_training.py | 9a970fb148ba182bd48c0a5d5d3427f39d92a3059a6ef07b75df8e05c3788820 |

[更新日志分支](engineering/paired_training.py#L232) 在旧日志存在时由发布者 A 直接读取，接收者 B 等待本次轮次公告。A 只从原日志沿用计时、时间戳与峰值，按本次重放结果重建其他字段。`pair.commit` 对已有内容做完整字节比较，成功后重新公告，B 核对日志值和摘要，两臂再对 journal 摘要达成一致。失败通过 `Pair.guard` 传播到本轮另一个进程。每个新轮次均核对先前历史，单次公告不能代替日志校验。

## 本地专项测试

Windows、Python 3.11。在 v0.6 下将 engineering、code 置于模块查找路径首部，以 unittest 加载 `test_paired_training`、`test_probe_paired_step`、`test_adapted_diagnostics`、`test_parallel_diagnostics`、`test_large_training`、`test_parallel_freeze`、`test_parallel_cases`。70 项用时 34.474 秒，69 项通过，1 项 Linux flock 重复协调器测试在 Windows 跳过。新回归测试复核首次发布、相同更新重放、B 臂更新不一致和旧 JSON 损坏。其余覆盖部分通知、对端异常、q 不符、非有限梯度、单臂保存失败、空批停止及重新启动限制。[配对测试](engineering/test_paired_training.py)

## 独立跨检查点中断注入

独立复用测试夹具的 CPU 双线程、小型 BF16 模型、合成轨迹与梯度，使用真实 FP32 master、SGD、保存、加载、摘要和双臂日志接口。仅使用临时测试目录。确认所加载的 paired_training.py 与本次 Git blob 匹配。固定种子 2026121103，扩展至 128 个合成题目和 16 步，每步 8 题，保留每八步一次检查点。

1. 在第 9 步 `update()` 完成日志发布后注入中断。确认第 8 步已保存两臂 .pt 和索引，第 9 步日志存在，第 16 步尚未保存。另一臂收到对端失败信号。
2. 在故障副本中把第 9 步 B 臂的 `norm` 增加 0.5。使用独立轮次从第 8 步恢复后，A 报 `Replay mismatch`，B 报 `Partner failed while waiting for update_09.json`。双端均保留 `failure.json`，异常文件字节得到保留，第 10 步尚未发布。
3. 独立正常场景使用原始第 9 步日志及新的收据目录。两臂分别重新采样验证第 8 步的 8 组，按原排程重算第 9–16 步的 64 组，各计 72 次组生成、64 次组梯度累积。两臂返回的检查点索引一致。第 16 步检查点两臂的 16 个历史摘要与全部更新日志逐项匹配。原 72 个组日志、9 个更新日志、2 个 .pt、初始索引和第 8 步索引共 85 个文件的 SHA-256 全部保留。

测试证明上次出现的双端互等已消除，且科学字段变化会引发本轮联停。本地试验使用合成数据，NFS 可见等待、双机吞吐和真机时钟应以目标容器实测为准。此前审查提出的科学性故障停机与基础设施中断分类仍适用。
