# EXP-002 v0.4 双容器部署

2026-12-13（北京时间）。TASK-025 部署验收 `COMPLETE`，EXP-002 v0.4 整体 `PARTIAL`。本轮覆盖上传资产解压、后训练模型与输入校验、八张 910B2 的首步前向。正式训练完成 0/6 个条件，参数更新 0 次。[协议与版本变更](spec_v0_4.md) · [独立实现审查](implementation_audit.md)

## 共享资产

| 用途 | 路径 | 实测 |
|---|---|---|
| 代码 | `/root/work/hajimi2026/projects/generalized-score-centering/experiments/EXP-002/v0.4` | 两节点运行记录中的 26 份文件与 Windows 逐项同 SHA-256 |
| 模型 | `/root/work/filestorage/models` | 8 个项目模型，原文件夹位置保留相对符号链接 |
| 数据集 | `/root/work/filestorage/datasets` | ZIP 中 223347 个文件、26082 个目录、51524698460 字节 |
| Benchmark | `/root/work/filestorage/benchmarks` | ZIP 中 14352 个文件、3437 个目录、27605987416 字节 |
| 实验输入 | `/root/work/filestorage/datasets/exp002-countdown-v0.4/data` | 4 份清单及 10 份 JSONL，两个容器均逐文件复核 |
| 检查点 | `/root/work/filestorage/ckpt/exp002-v04/workspaces` | 预检输出根目录已创建 |

两份原始 ZIP 位于 `/root/work/filestorage/hajimi2026`。各自按包内目录原样展开，逐项核对 CRC 和文件长度，合计 79130685876 字节。解压后共享盘可用约 1.43 TB。各目录的文件数和原包 SHA-256 见 [datasets](verification/datasets_inventory.json) 和 [benchmarks](verification/benchmarks_inventory.json)。

0.6B 单文件 311 个张量，1.7B 两片分别为 310 和 1 个张量。按部署现场记录权重与配置，核验索引并在各自节点重新计算文件摘要。两个模型使用各自的聊天模板及 `enable_thinking=False`，EOS 为 151645。题目沿用 v0.3 固定分区，独立计数 20000/1000/1000，VCPO 取训练前 9000 条。Windows 与服务器分别复算 44000 条证明和答案。两次全量渲染各有 22000 条，长度 71 至 85 token。构建日志中的中间目录经校验后移至上表实验输入位置。[模型摘要](code/model_pins.json) · [输入摘要](code/input_pins.json) · [构建记录](logs/countdown_stdout.log)

## 两节点实测

| 节点 | 后训练模型 | 容器声明的物理设备 | 组内最大概率坐标差 | 最大行归一误差 |
|---|---|---|---|---|
| [主容器](verification/node_0/node.json) | Qwen3-0.6B | 0,2,6,7 | 0 | 4.71061e-9 |
| [工作容器](verification/node_1/node.json) | Qwen3-1.7B | 5,0,1,4 | 0 | 4.35222e-8 |

每机按本地逻辑卡对 `0,1` 和 `2,3` 分两个进程顺序执行。每卡加载本机分配的模型，用验证集第 1 道题的 73 个提示 token 做一次 BF16 eager prefill。每个模型四次输出的 151936 维 FP32 概率向量哈希一致。该结果的覆盖范围为单提示词、单位置、无梯度。长序列概率、全参反向、奖励和恢复四项门禁仍待执行，后续按 [协议冻结记录](protocol_freeze.md) 进入执行冻结。

## 复核

在本目录运行以下命令。Windows 可用 `py -3.11` 替换 `python3`。后训练版 23 项及既有版 21 项通过。[新版测试](logs/windows_posttrained.log) · [原版测试](logs/windows_legacy.log)

```bash
python3 -B code/verify_archive.py
python3 -B -m unittest discover -s code -p 'test_*.py' -v
bash launch_2x4_preflight.sh --plan
bash launch_8card_preflight.sh --plan
```

两端的 `--plan` 配置均已核对。复测时在各自容器执行对应的单行命令，使用全新输出目录。

```bash
python3 -Bu code/check_node.py 0 verification/recheck_0
python3 -Bu code/check_node.py 1 verification/recheck_1
```

两容器共享同一代码目录。正式四阶段预检入口为 [双机](launch_2x4_preflight.sh)，两端分别传入 `--node 0`、`--node 1` 以及相同的新 `--run-id`。单机使用 [八卡入口](launch_8card_preflight.sh)。计算结果和恢复检查点按运行 ID 存放，共享根清单记录阶段状态。
