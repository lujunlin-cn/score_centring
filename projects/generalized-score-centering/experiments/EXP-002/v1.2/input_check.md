# EXP-002 v1.2 固定输入与快照复核

2026-12-16 本机核验通过。由 v0.5 的作者题库和 v1.1 RUN-002 的原始归档独立重建 [inputs.json](inputs.json)，逐字段一致。

- [协议](protocol_freeze.md)提交为 `d6de15584924a181fb001d13275bf0e1dd4ac1de`，LF 文件摘要为 `bac0ccfa2d61af2bb9167e3ea083fea450330d8415ffc64079ae0d41291fcfff`。
- 清单原始文件 SHA-256 为 `754355bea0df35d6bb5eb90d0e9ad3e50fb2dc77ea3fc5e214216168848c80ce`，按 runtime11.digest 规范化后的摘要为 `9d99b36d10757d6f219d9933ef9bf5a2f4871fd8c1659ba0f05fe7c55ed7ac7b`。
- 统计样本为 24 道校准题和 96 道确认题，另有一题工程冒烟。校准用原始测试分区的零基索引 [416,440)，确认用 [448,544)，三种子按顺序分别分得 8 题和 32 题。保留 [440,448)。每题保留作者 `source_index`，另加分区位置 `split_index` 和 D 提示的 `interface="tags"`。
- [输入代码](code/input12.py)重算语义 ID 并用 AST 和 Fraction 校验 proof、reference。校准、确认之间以及与历史 [0,416)、作者训练、筛选、消融、奖励和工程题比较，语义 ID 和排序数字多重集交集均为空。

## 快照证据

用原训练程序复核三条 32 步双臂提交链，检查 96 份索引与原始传输清单的摘要、每步训练批次、双臂状态、收据与历史权重尺寸。本次完整实读三个目标 A32 文件，共 7,152,897,273 字节。每份含 310 个唯一参数张量，共 596,049,920 个参数。逐文件核对 SHA-256、元数据、FP32 主权重、BF16 投影和 SGD 状态。

| 种子 | A32 文件 SHA-256 |
| --- | --- |
| 2026121401 | `25e05904f25a6f501ec2aee130143087e22036c93fc5382f5ce646bfda0c8f33` |
| 2026121402 | `4fca881837da66c69ac2aeb4e1e899d4a7e44a33749edf4ac9fdd9e4817c9888` |
| 2026121403 | `e796152e5b54f480db2a656fe8fdfa9ac6b9cb49576e88bcf07f9f1044fefdfb` |

## 复核命令

从仓库根目录运行。归档根目录应含 RUN-002。

```powershell
py -3.11 -B projects/generalized-score-centering/experiments/EXP-002/v1.2/code/input12.py --archive-root D:/Score_centring/exp002-v11 --check
py -3.11 -B -m unittest discover -s projects/generalized-score-centering/experiments/EXP-002/v1.2/code -p test_input12.py -v
```

真机按 `input12.load_snapshot(seed, path, device)` 读取给定的 A32 文件。加载器使用本协议输入清单、v1.1 和 v0.6 的运行模块与模型输入清单，在进程本地逻辑卡 0 或 1 恢复模型。原始历史链核验在本机完成。真机加载时重新核验文件大小、摘要、身份、参数顺序、形状、类型、SGD、FP32 和 BF16 摘要，要求全参可求导并处于 eval 模式。Windows 核验范围为归档和 CPU 张量。NPU 实例化与设备位置作为独立工程门禁验收。
