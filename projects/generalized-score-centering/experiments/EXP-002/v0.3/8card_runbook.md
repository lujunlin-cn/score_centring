# EXP-002 v0.3 八卡预检

Human 于 2026-12-12 指示先准备脚本，换机通知后再使用。当前 `IN_REVIEW`。八卡调度只用于工程预检，按 [冻结协议](spec_v0_3.md) 检验同形采样和学习路径。正式六个种子条件另行执行冻结。

## 迁移和离线检查

完整迁移本目录，包括 `verified_data_37e44e1.tar.gz`。沿用焕新镜像，预期 Python 3.12、torch/torch-npu 2.10、Transformers 5.5.4 和 NumPy。脚本在独立输出目录解包题库并逐文件复核哈希。在 `/root/work/filestorage/` 下挂载 `Qwen3-0.6B-Base` 与 `Qwen3-1.7B-Base` 两个完整目录，包含 [模型清单](code/model_pins.json) 中的源信息、配置、分词器和 safetensors。

在本目录执行以下命令，`--plan` 只打印分配。离线回归使用 CPU PyTorch，模拟硬件输出仅用于调度测试，写在临时目录。

```bash
bash launch_8card_preflight.sh --plan
python3 -B code/verify_archive.py
python3 -B -m unittest discover -s code -p 'test_*.py' -v
```

## 自动链

换机后核对 `npu-smi info` 和容器逻辑设备。分组以 [device_plan_8card.json](device_plan_8card.json) 为准。进程内 `npu:0` 为冻结采样器，`npu:1` 为学习器。0.6B 的 A 与 B 共享实际 q 和轨迹，更新测试保留独立的参数和梯度。1.7B 仅 A。

| 容器逻辑设备 | 模型 | 概率 batch | 全参反向与恢复 | 奖励验证集索引 |
|---|---|---|---|---|
| 0,1 | 0.6B | 1、8 | A/B | 0 至 15 |
| 2,3 | 0.6B | 2、4 | 等待 | 16 至 31 |
| 4,5 | 1.7B | 1、8 | A | 0 至 15 |
| 6,7 | 1.7B | 2、4 | 等待 | 16 至 31 |

收到换机通知并核对环境后，在服务器本目录运行。也可用 `hx submit` 在相同目录执行下列命令，使用固定请求 ID 查询进度。

```bash
bash launch_8card_preflight.sh
```

默认输出到 `/root/work/filestorage/hajimi2026/workspaces/exp002-v03-8card-<UTC时间>`。可显式传入全新目录。已存在的输出目录会触发退出。运行状态、阶段、命令和文件哈希见 `run_manifest.json`，各进程的原始输出见 `logs/`。

1. 概率。沿用 RUN-002 批量位置限制下的双端 HF eager 增量缓存路径。随仓库部署时复测 EXP-003 扩展的位置检查。单独部署缺少历史扩展时在 `worker.json` 记录。按每条 1024 token 压力轨迹的 32、128、512、1024 前缀记录 32 项比较。合并后检查 8 份轨迹及其统计量，坐标和行归一化误差上限均为 `2e-6`。
2. 全参梯度。核对短序列前缀重算、A/B 等价性及满长反向，显存不足时按 8、4、2、1 回退。记录实际微批和峰值 HBM。
3. 奖励。每个模型各取前 32 组，每组 8 条。仅首个 EOS 终止。重解码并复查每条判分，至少 13 条正确且至少 7 组混合，要求同一混合组内所有目标臂梯度有效。未通过时保留 `reward/summary.json` 和逐条分类，格式修复须单独记录，限复测一次。
4. 恢复。使用包含混合奖励的连续 8 组验证轨迹，每臂做 1 次隔离 SGD 测试。按有效 token 总数缩放、裁剪并更新。独立加载保存的 FP32 参数及优化器，核对 BF16 权重和重放的 token、q 哈希。检查点位于 `recovery/`，索引见 `checkpoint_manifest.json`。

任一阶段失败时记录 `BLOCKED` 并停止后续阶段。`GATES_PASSED` 表示以上预检在本轮通过，正式训练步数为 0。真机运行、六个种子条件、统计诊断和独立结果审计各自保留执行证据。
