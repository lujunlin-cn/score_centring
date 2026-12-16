# TASK-038 · 原始证据与校验

本次归档来自 `/root/work/filestorage/ckpt/exp002-v11`。Windows 路径为 `D:\Score_centring\exp002-v11`，保留 `RUN-002`、`engineering` 和 `qualification-six-001` 三个子目录。源清单包含 3,551 个普通文件，合计 558,414,802,672 字节。另有五个链接，Windows 以目录和 NTFS 硬链接对应。镜像路径按源清单统计一次。

| 文件 | 用途 |
| --- | --- |
| [inventory.json](inventory.json) | 原始路径、长度、时间戳、链接、空目录 |
| [hashes.json](hashes.json) | 文件逐项 SHA-256。清单自身 SHA-256 为 `73fceb04e9d20c7759847962381cbe6f8d4792adb3506c0b86dc5bafbb347508` |
| [delta_manifest.json](delta_manifest.json) | 234 个检查点文件中，原始锚点 2 个、可逆差分 226 个、字节相同的副本 6 个。以还原后 .pt 的原始摘要验收。 |
| [link_cleanup.json](link_cleanup.json) | 旧模型目录中移除的 8 个符号链接、对应的目标和单独保护的 Qwen3.5-9B 路径 |

## 复算

### 用 Git 检出文件一键审查

在完整历史检出目录的根目录，使用 Git、Python 3.11 和 NumPy。临时文件系统需支持硬链接，约需 0.5 GB 用于解包。脚本仅做 CPU 验证。审查目录中包含三个种子的轨迹、诊断、逐步状态收据、工程门禁、发布文件和重抽原件。

```powershell
py -3.11 -B projects/generalized-score-centering/experiments/EXP-002/v1.1/runs/RUN-002/verification/replay_audit.py
```

[复算入口](../replay_audit.py)在临时空目录逐件核对 2,973 个源摘要并重建五个链接，然后执行[来源核验](../provenance/check_provenance.py)和[独立统计重建](../independent/recompute.py)。输出包含两个 PASS 和可与审查回执比较的 JSON。检查覆盖 RUN-002 的 2,251 份轻量记录及 qualification-six-001 的 722 份工程记录。192 个正式权重的文件身份来自清单，权重实读另由全量归档核验。脚本使用已保存的全参数内积、逐条轨迹和位置抽样记录。

| 压缩原件 | 文件数 | 包 SHA-256 |
| --- | ---: | --- |
| [执行和工程](evidence_execution.tar.gz) | 764 | `f5b8ff5819f72472ee6df8920b186f43af700c62b6881c91d9145d51151c9a10` |
| [种子 01](evidence_2026121401.tar.gz) | 736 | `4be4182c6b795d4e1003454f1b265f9bd06511c3399cc4fef138b8786bfd6f7b` |
| [种子 02](evidence_2026121402.tar.gz) | 736 | `2ec01a933dfbe4764ea1111ca2499986208fd00a616ccb48f02a3b0f540eac11` |
| [种子 03](evidence_2026121403.tar.gz) | 736 | `8522e9d0fad896bed4cdf78bde3481ecee4e274e2c34cb0aaeb359e5520087d4` |
| [配对重抽](../../logs/bootstrap.json.gz) | 1 | `c5cd8464129ffdb1a9ea2fb3a6724797ef16b08ebdd192149eeee646690ca98f` |

发布包中 185 份成员逐项对应本地 SHA-1 提交 `6486504be6e6849e3373296c0fe18f341bbba5e0` 及 GitHub SHA-256 树所在的提交 `e79b3efb223a8a6db6ef99a03e383ceeeace7f917fbed5fef51e50078ff6986d`。两个历史的提交粒度不同，核对范围为发布成员。

### 用 D 盘归档复算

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

`COMPLETE`. 3,551 个源文件全部匹配，五个链接映射通过，无额外文件及空目录错误。Windows 端最终实读核验已完成。

## Final archive receipt

The Windows archive was fully verified at 2026-12-16 16:33 Asia/Shanghai. [final_verified.json](final_verified.json) reports 3,551 of 3,551 files, 558,414,802,672 bytes, five link mappings, and zero missing, size, or unexpected-file errors. The [remote release](release_receipt.json) completed at 2026-12-16 08:44:32 UTC (16:44:32 Asia/Shanghai). It processed 234 checkpoints and 226 deltas, totaling 690,644,293,780 logical bytes, while retaining 3,317 evidence files. Available space was 127,303,417,856 bytes at release and 803,643,326,464 bytes in a separate filesystem check at 18:04:49 Asia/Shanghai. These readings measure the entire volume.

The CPU checkpoint audit completed at 2026-12-16 16:32 Asia/Shanghai. It checked 192 paired checkpoints, 310 tensors, 596,049,920 parameters, and matched the pinned Qwen3-0.6B model hash. The minimum BF16 changed-element count was 606,738 and the maximum was 2,427,642. The maximum reported-versus-recomputed FP64 displacement relative gap was 0.0004972268.
