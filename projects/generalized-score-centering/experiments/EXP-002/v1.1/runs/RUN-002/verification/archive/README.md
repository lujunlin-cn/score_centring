# TASK-038 · 原始证据与校验

本次归档来自 `/root/work/filestorage/ckpt/exp002-v11`。Windows 路径为 `D:\Score_centring\exp002-v11`，保留 `RUN-002`、`engineering` 和 `qualification-six-001` 三个子目录。源清单包含 3,551 个普通文件，合计 558,414,802,672 字节。另有五个链接，Windows 以目录和 NTFS 硬链接对应。镜像路径按源清单统计一次。

| 文件 | 用途 |
| --- | --- |
| [inventory.json](inventory.json) | 原始路径、长度、时间戳、链接、空目录 |
| [hashes.json](hashes.json) | 文件逐项 SHA-256。清单自身 SHA-256 为 `73fceb04e9d20c7759847962381cbe6f8d4792adb3506c0b86dc5bafbb347508` |
| [delta_manifest.json](delta_manifest.json) | 234 个检查点文件中，原始锚点 2 个、可逆差分 226 个、字节相同的副本 6 个。以还原后 .pt 的原始摘要验收。 |
| [link_cleanup.json](link_cleanup.json) | 旧模型目录中移除的 8 个符号链接、对应的目标和单独保护的 Qwen3.5-9B 路径 |

## 复算

发布清单内 12 项均已在 Windows 实读核验。仓库内直接保存其中 11 项，另有 [Bootstrap 完整压缩副本](../../logs/bootstrap.json.gz)。解压后逐字节比对通过。`D:\Score_centring\exp002-v11\RUN-002\result\logs\bootstrap.json` 为 109,856,705 字节，SHA-256 为 `fe558d9fa456e098be7a27329e939dcbb8f7eb23ee156a6b766464c981665009`。全量种子数据和原始检查点均按清单在 D 盘对应路径存放。正式运行使用的目录是 `RUN-002`，其余两个目录仅用于工程验收。

在 Windows 仓库根目录使用已配置项目依赖的 Python 3.11，以源端摘要核对原始收据和统计量。

```powershell
$verification = 'projects/generalized-score-centering/experiments/EXP-002/v1.1/runs/RUN-002/verification'
$archiveRun = 'D:/Score_centring/exp002-v11/RUN-002'
py -3.11 -B "$verification/check_effects.py" $archiveRun "$verification/archive/hashes.json"
py -3.11 -B "$verification/mechanism_check.py" $archiveRun
```

[源端全量复算](../remote_verification.json) · [本地复算](../effects_check.json) · [事后探索性分解](../mechanism_check.json) · [决策依据](../../research_decision.md)

## 全量回传状态

`PARTIAL`。源清单和差分清单已封存。原始 .pt 仍在回传和独立实读校验。完成判据为 3,551 个源文件全部匹配、五个链接映射通过、无额外文件及空目录错误。远端按固定清单校验和释放后另存回执。
