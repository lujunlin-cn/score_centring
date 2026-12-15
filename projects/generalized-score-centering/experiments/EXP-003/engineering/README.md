# EXP-003 · Qwen3-1.7B 和 14B 存储与恢复脚本

2026-12-15 · TASK-036 · IN_REVIEW。适用范围为新运行的断点保存与恢复、按参数分片归约 Gram 矩阵、Windows 归档和容量检查。正式的训练臂、种子、步数、题目及诊断计划由后续研究决策确定。EXP-002 v1.1 的历史权重文件属于原有完整检查链，请继续用其原始恢复入口。

## Windows 本地复验

在仓库根目录运行下列命令。测试环境为 Windows、Python 3.11.9、PyTorch 2.5.1+cu121 的 CPU 路径、Transformers 4.53.2、NumPy 2.3.1、safetensors 0.5.3。全部测试使用临时文件。hx 传输用模拟端点测试。数值对照会从仓库相对位置导入 EXP-002 的原始目标函数和 Gram 实现。

```powershell
py -3.11 -B -m unittest discover -s projects/generalized-score-centering/experiments/EXP-003/engineering -v
```

以下例子在本目录运行。`plan` 的输入按十进制 GB 计，`--volume` 可读取本机挂载点。空间不足时脚本退出码为 2。`smoke` 使用本地构造的小型 Qwen3、合成奖励、8 条单 token 轨迹，比较共享 q 的两个全参数 SGD 分支和稠密 Gram 参考结果。采用 CPU FP32，模型分别启用和关闭词嵌入权重绑定。单进程模拟分片布局，另有两进程 Gloo 故障测试。

```powershell
py -3.11 -B prepare.py 1.7B plan --free-gb 1000
py -3.11 -B prepare.py 14B plan --free-gb 1000
py -3.11 -B prepare.py 14B plan --no-offload --free-gb 1000
py -3.11 -B prepare.py 1.7B layout
py -3.11 -B prepare.py 14B layout --ranks 6
py -3.11 -B prepare.py 1.7B smoke
py -3.11 -B prepare.py 14B smoke
```

## 容量假设

| 模型 | 每个种子的示例里程碑 | 训练安排 | 峰值双臂权重对数 | 含开销及 100 GB 余量的最低可用空间 | D 盘三种子里程碑纯权重 |
|---|---|---|---:|---:|---:|
| 1.7B | 16、32、64 | 三种子并行，每臂 1 份 | 15 | 391.98 GB | 123.88 GB |
| 14B | 16、32 | 三种子依次执行，每臂 6 分片，种子间完成归档与释放 | 6 | 925.51 GB | 708.88 GB |
| 14B | 16、32 | 三种子依次执行，所有种子在训练卷保留最终两步与里程碑 | 10 | 1,402.82 GB | 708.88 GB |

按两个 FP32 主权重、无动量 SGD 计算，每次保存另计 1% 或 64 MiB 中较大者，单独计入一份 BF16 初始权重、80 GB 数据与日志和 100 GB 余量。每步写入时保留两对已提交权重，里程碑按集合去重。用 `--milestones 16 32 64 --ranks 6` 等参数可以复算和操作自定义布局。最后一个里程碑即本次运行终点。14B 计划要求前一个种子完成诊断、归档和 `close` 后才开始下一个种子。容量为估算，传输期间额外复制大文件、按层外溢、变更优化器或外部任务占用需要重新计算。每次写盘在同一训练根加锁，检查当前实际余量。

## 接入训练端

`prepare.py 1.7B inputs <权重目录>` 按仓库的后训练权重清单检查 SHA。`prepare.py 14B inputs <权重目录>` 校验固定版本的模型配置与分片索引，读取 safetensors 头部核对参数总数、类型、名称、映射，生成权重与 tokenizer 文件的 SHA。14B 首次实物哈希需与可信来源核对，执行冻结后将输出 JSON 交给 `inputs` 的 `--trusted` 参数复查。输入命令使用仓库内的 `references` 与 EXP-002 的 `model_pins.json`，保留原相对目录。

`layout` 在 meta 设备上构造完整参数形状。模型结构取自官方 [1.7B 配置](https://huggingface.co/Qwen/Qwen3-1.7B/raw/main/config.json) 和 [14B 配置](https://huggingface.co/Qwen/Qwen3-14B/raw/main/config.json)。1.7B 绑定嵌入后为 310 个唯一张量，14B 为 443 个。`model_layout.split_named` 按名称顺序在完整张量之间切分。14B 六分片每臂各片约 9.72–9.96 GB。首次正式写入按全尺寸布局摘要核验每个分片的名称、形状和顺序。后续写入与第一步比较。

新运行使用独立根目录，建议 `/root/work/filestorage/ckpt/exp003`。A、B 的 `master` 和对应 SGD 均来自各自独立的学习器。`PairedIO` 支持 1.7B 每种子一个进程同时持有 A/B，14B 每个 rank 各持有 A/B 的一个本地分片。每个唯一命名参数分给一个 rank，所有 rank 使用同一份执行配置摘要和轨迹。分片生产端负责参数分配、全局裁剪和更新。传给保存器的是完整 CPU FP32 张量或按完整参数切开的分片。若上游使用扁平参数切割，保存前须按 `split_named` 的边界还原完整参数名称和形状。

```python
from checkpoints import Checkpoints
from paired_io import PairedIO
from policy_storage import Policy

policy = Policy.for_model(model, run_id, seed, execution_sha256)
store = Checkpoints(storage_root, policy)
io = PairedIO(store, group=host_gloo_group)  # 单进程传 None
arms = {arm: (learner.master, learner.optimizer) for arm, learner in learners.items()}
resume = io.restore(arms)
if resume is not None:
    for learner in learners.values():
        learner.project()
    # 训练端按设备还原 resume['rng_states']，再核对上一批轨迹、q 与奖励。
    next_step = resume['step'] + 1
else:
    next_step = 1

# 在一次完整、已通过数值门禁的 A/B SGD 更新后调用。
io.save(next_step, {'step': next_step, 'groups': group_records, 'metrics': metrics}, arms, rng_state)
```

训练端提供每个 rank 的生成器字节状态，并在 `groups` 中保留真实轨迹、奖励、优势、概率摘要和重放所需信息。脚本校验身份、摘要、布局、SGD 状态、有限性、分片覆盖与目录链。训练器负责科研门禁、重放和数据选择。任何 rank 出错时整组重启，避免继续使用部分恢复的内存状态。中断时保留最近提交结果，重启会清理未提交写入及补齐未完成的发布记录。检测到已提交内容损坏会停止，保留检查现场。每个种子使用单一协调进程。

`shard_gram.distributed_gram` 接收 `(offset, centered, raw)` 的有序块流，每块形状为 8 × 分片宽度，`group_id` 绑定权重、分片布局及回答顺序。每个 rank 覆盖一个连续区间，详细模式输出 SC、原始及 SC 行 × 原始列的交叉矩阵。局部内积和跨 rank 合并使用 FP64。主机 Gloo 仅交换固定大小的矩阵和索引。梯度生成、跨题诊断和正式训练调度仍由上游实现提供。

## 已完成种子的 Windows 归档

在有同一共享卷的 Jupyter 环境核对 `hx doctor --profile … --json`。下面的环境变量来自新任务执行冻结和本机已登录的 hx 配置。例子假定 hx 工作根为 `/root/work`，`--source` 相对 `--project`。若使用 Windows 上的现有本地源目录，可只提供 `--source` 和 `--dest` 两个目录以及相同的运行身份。

```powershell
$runArgs = @('--run-id', $env:GSC_RUN_ID, '--seed', $env:GSC_SEED, '--execution-sha256', $env:GSC_EXECUTION_SHA256)
$archiveRoot = 'D:\ScoreCentering-Archive\EXP-003'
py -3.11 -B prepare.py 14B archive @runArgs --source filestorage/ckpt/exp003 --profile $env:HX_PROFILE --project . --dest $archiveRoot
py -3.11 -B prepare.py 14B verify @runArgs --dest $archiveRoot
```

`archive` 复制种子策略、所有步骤的轨迹、清单、封存与索引记录，另外拉取里程碑的 A/B 权重。使用 `hx get --resume`，中断后重跑同一命令。脚本双端比对内容摘要，核验全部历史和里程碑后生成 `archive_verified.json`。独立评测、诊断产物以及其他训练日志仍由实验归档流程保存。`verify` 在 Windows 本地重新读取权重及全部历史，输出回执路径和 SHA-256。回执摘要由操作方从已复核的 Windows 输出独立传递，作用是核对文件完整性。

完成需要这些权重的诊断后，将该回执复制到训练机，使用 Windows 复核得到的 SHA-256 执行 `close`。该命令会释放此种子最终步之前的权重，保留最终 A/B 对和所有历史记录。新种子使用其自己的 ID。训练根与 Windows 归档根须分开。

```bash
python3 -B prepare.py 14B close --root /root/work/filestorage/ckpt/exp003 \
  --run-id "$GSC_RUN_ID" --seed "$GSC_SEED" --execution-sha256 "$GSC_EXECUTION_SHA256" \
  --receipt "$GSC_RECEIPT_FILE" --receipt-sha256 "$GSC_RECEIPT_SHA256"
```

## Windows 验收记录

[测试日志](windows_tests.log) · [滚动存储](checkpoints.py) · [双臂分片协调](paired_io.py) · [分片权重](learner_state.py) · [Gram 归约](shard_gram.py) · [归档接口](archive.py)

2026-12-15 的本地套件通过 52 项。小型 Qwen3 在第 3 步重新加载，后续第 4、5 步行为和主参数逐位一致。单分片和六分片的 Gram 与完整矩阵对照均通过。两进程 Gloo 测试注入单 rank 缺失 B 臂、轨迹不一致以及提交时异常后重试。其他覆盖项包括空间不足、写入中断、串步、历史篡改、归档损坏、归档目录误作训练根和重复执行。复核指出的跨步骤绑定、回执核对、两份恢复权重校验、读写目录区分与容量复算均加入了回归用例。

真机待验范围包括 910B2 分布式学习器接线、完整尺寸反向与恢复、焕新 NFS 锁和硬链接、实际 HBM 及空间峰值、hx 大文件传输吞吐与中断重试。实验协议、独立实现审查和执行冻结见仓库工作流。
