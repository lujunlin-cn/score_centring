# EXP-002 非 Base 权重探索性预实验

2026-12-10（北京时间）。状态 `PARTIAL`。同权重梯度诊断已完成，单步训练试验观察到常数奖励，正式 EXP-002 仍为 `NOT RUN`。

## 资产和服务器

- 两份 ZIP 解压均返回 0。数据集目录为 `/root/work/filestorage/hajimi2026/assets/datasets`，benchmark 目录为 `/root/work/filestorage/hajimi2026/assets/benchmarks`。原始 ZIP 保存在 `archives`。解压后 `filestorage` 显示 65 GiB 可用。
- 已从旧压缩包读取 `Countdown-Tasks-3to4/data/train-00000-of-00001.parquet`，共 490,364 行。本次读取该文件的独立解压副本，已用 `cmp` 和 SHA-256 核对资产目录里的副本。SHA-256 为 `a1b37bea0f439c858b11b908daa682e521f13f9592f1866b08650f58b730d126`。
- 双卡 Ascend 910B2 各 65,536 MiB。Python 3.12.13、torch 2.10.0+cpu、torch_npu 2.10.0、Transformers 5.5.4。Gated DeltaNet 使用框架提示的 PyTorch 实现。行为策略卡采样后将实际 FP32 概率传给 learner 卡，BF16 模型执行，FP32 概率和能量统计。
- 两份非 Base checkpoint 权重 SHA-256 分别为 `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696` 和 `aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1`。

## 实际执行结果

- 0.8B 和 2B 分别在 2 个固定 prompt groups 上各采 4 条，共 16 条。每条都通过整序列中心化目标的一次反传计算了完整文本参数梯度能量。每模型 2 条轨迹计算四个分层位置的局部梯度和 HT 跨项。逐条复核梯度能量有限且为正，跨项等于完整能量减去 HT 局部能量。两次执行均返回 0。
- 起始权重相同时，缓存解码的 sampler 与一次整序列前向的 learner 之间，逐轨迹 token 平均 KL 在 0.8B 为 `6.573e-4` 到 `1.124e-3`，在 2B 为 `3.743e-4` 到 `7.814e-4`。观测存在计算路径差异，须在正式实验中做相同计算路径对照。首批 16 条回报均为 0。
- 0.8B 单步试验独立预选 8 个三数直接求和题组，每组 4 条响应。32 条验证奖励均为 0，组内中心化 advantage 全为零，程序按预先设定的条件跳过 AdamW 并记录 `INCONCLUSIVE_NO_MIXED_REWARDS`。本批未产生非零 Policy Lag 的观测或可用于回答 H2/H3 的奖励差异。
- 工程配置使用非 Base 权重、旧包数据、seed `20261210`、96 或 128 个响应 Token，以及小样本量。正式 Base 实验的固定 Reasoning Gym 数据按待冻结规范生成，详见 [独立协议审查](../protocol_review.md)。

## 复现和原始文件

服务器工作目录 `/root/work/filestorage/hajimi2026/workspaces/exp002-nonbase.35pzueUj`。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
data=/root/work/filestorage/hajimi2026/assets/datasets/Countdown-Tasks-3to4/data/train-00000-of-00001.parquet
python3 -u exp002_nonbase_pilot.py --model 0.8B --dataset "$data" --output rerun-0.8B
python3 -u exp002_nonbase_pilot.py --model 2B --dataset "$data" --output rerun-2B
python3 -u exp002_nonbase_lag.py --dataset "$data" --output rerun-lag1-0.8B
```

- [rollout_diagnostics.tar.gz](rollout_diagnostics.tar.gz) 包含两份 manifest、原始轨迹、执行日志和退出码。SHA-256 为 `46a7b81fa65142a62a06b719f1461717afd4f4cd86f3455e927a13e3ad28dae5`。
- [lag1_attempt.tar.gz](lag1_attempt.tar.gz) 包含训练候选的全部原始响应、奖励、配置、退出码和日志。SHA-256 为 `1a070b5113801dc1ab443a218a3dcd7238a646583713915fcabb4a259f9be2e2`。
