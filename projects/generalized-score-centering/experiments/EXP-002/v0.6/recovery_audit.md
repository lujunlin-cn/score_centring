# EXP-002 v0.6 · 中断恢复实现审查

2026 年 12 月 14 日，北京时间。TASK-029，RUN-001。GPT 独立复审同意恢复入口进入真机复测。实验状态为 **PARTIAL**。上次中止时的隔离 SGD、保存、重载和重放结果仍须从服务器取证。六条件正式训练完成 0/6。正式执行及 EXP-003 准入分别见[预实验协议](spec_v0_6.md)和[资源测算](../../EXP-003/compute_budget.md)。

## 范围与修订

研究者指定两台各四张 910B2 服务器的使用窗口为 2026 年 12 月 14 日 08:00 至 12 月 15 日 14:00，合计 30 小时、上限 240 卡时。程序将这两个边界换算为 UTC 的 12 月 14 日 00:00 和 12 月 15 日 06:00。入口检查启动时刻，Linux 闹钟限制等待和运行时长。触发启动仍需实际调度。

首轮独立审查提出同一原试验重复启动、遗留 RUNNING、Worker 无限等待、超时后继续占用资源、部分回执及来源绑定等风险。复审检查了每节点排他锁、旧进程与心跳检查、双向实例握手、文件快照、恢复清单、联合终态和时间限制。复审范围为[接续入口](engineering/continue_recovery.py)、[现场清单](engineering/inspect_recovery.py)、[正式入口的交接校验](code/run_experiment.py)、[打包](package_formal.py)和[回归用例](engineering/test_continue_recovery.py)。

只有确认人工中止且原始证据完整时才可复用已提交的回执，或重做该节点缺失的八题恢复块。原参数、随机种子、题序、奖励、Token、q 和归一化分母均受核验。单独子进程收到 SIGINT 而控制器仅记录 `exited -2` 时会拒绝自动恢复，须对照原日志查明原因。旧进程、真实算法异常、原目录变更、模型或实例不符均需保留现场。[原门禁审查](g03_audit.md) · [原终态检查](engineering/verified_g03.py)

## 发布物与本地验证

| 对象 | 标识 |
|---|---|
| Windows 受审代码 Git SHA | `739c457912b20cdb14d7bcaa5330a6018c92745f` |
| `gsc06-recovery-739c457.tar.gz` SHA-256 | `8d4d93973fcfc3344208103a44745d199d5a3a3556771919a8e494dfc2b1700a` |
| `release.json` SHA-256 | `4b83e86ed6d0e7a60eb711eee5e87ea3af0c6f9aad80263479e5c354f8be407c` |
| [确认快照 B](logs/g03_confirmation_b.tar.gz) SHA-256 | `a4551615ff82980df97c40963b22ac79844353b899daee517b4f938d0071d1f0` |
| [解包测试](logs/recovery_package_739c457.log) SHA-256 | `eecf2a5de0f5ede281deb88e872d58af17c74c4cc07f08dac44c74196b6f433a` |
| [原始历史复核](logs/recovery_history_739c457.log) SHA-256 | `2389e4da8b21d2ac2228cbf5d9d2327fa5a095ab4ff1bd0d59991799ca2005d5` |

Windows Python 3.11 从受审提交打包。逐项复核 43 个发布文件，快照独立校验。解包目录运行 `python -B -m unittest discover -s code -v`，35 项中 31 项通过、4 项需要历史 Git 对象。完整工作区在本目录运行 `python -B engineering/test_verified_g03.py -v`，6 项全通过，覆盖上述 4 项及已运行的 2 项。合计 35 项不同用例。日志仅规范化 Windows 换行为 LF，解包测试原流摘要为 `bc56e070ce347fea301225ca25999c8fdfcdf1ae4affdeae2af8b1d154589933`。Linux 排他锁、信号清理、进程生命周期和双机心跳的实机行为待核验。GitHub 镜像与本机的 Git 对象算法不同，复建时逐项比对清单内容并记录真实提交和新归档摘要，gzip 时间也会影响归档字节。

## 真机交接

1. 确认主机和 Worker 身份、共享盘、可用设备、原作业退出状态、旧心跳与日志。保留 `/root/work/filestorage/ckpt/exp002-v06/workspaces/exp002-v06-2x4-run001-g03`。优先检查原联合终态，已有完整终态时通过原校验程序核对。现场与快照不一致时停止并记录差异。
2. 用全新目录 `/root/work/hajimi2026/releases/gsc06-recovery-739c457` 解包受审发布物。两端核对归档、清单、快照及环境。加载 Ascend 环境后使用以下命令检查。协调进程的 `EXP002_PAIR` 应为空。

```sh
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python3 -B -m unittest discover -s /root/work/hajimi2026/releases/gsc06-recovery-739c457/code -v
python3 -Bu /root/work/hajimi2026/releases/gsc06-recovery-739c457/code/continue_recovery.py --inspect
```

3. 对照 `--inspect` 两端输出、人工中止和现场停机证据，核查原实例和受审算子，保留每端 71 份奖励文件和 256 条回答。两模型均只重放编号 0–7 组，微批 2，分母分别 17,307 和 26,173。实证齐备后在部署目录独占创建 `recovery_freeze.json`，`inputs` 为完整检查输出，记录实际环境、检查证据、命令和时间，`reason` 为 `human_interruption`，`previous_jobs_stopped` 为 true，`status` 为 `REVIEWED`，使用全新 `run_id` 如 `exp002-v06-2x4-run001-recovery-01`。
4. `PIN` 取冻结文件实际 SHA-256，主机执行第一行，Worker 执行第二行。每端由 0/1 卡进行恢复。两端 `NODE_PASSED`、联合 `GATES_PASSED` 和正式入口重新验证均必须成功。正式入口通过 `--recovery-freeze-sha256` 接收同一摘要。

```sh
python3 -Bu /root/work/hajimi2026/releases/gsc06-recovery-739c457/code/continue_recovery.py 0 "$PIN"
python3 -Bu /root/work/hajimi2026/releases/gsc06-recovery-739c457/code/continue_recovery.py 1 "$PIN"
```

正式入口当前每次使用设备 0/1，两个模型顺序交接。额外设备的加速实现须在隔离工程题上验证同形概率、梯度、更新、恢复及整步时钟，单独复审和执行冻结。正式训练的状态、H1–H4、统计精度与独立结果审查待后续取证。
