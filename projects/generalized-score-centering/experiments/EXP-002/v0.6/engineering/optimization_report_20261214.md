# EXP-002 v0.6 训练速度优化阶段报告

- 日期 2026-12-14 北京时间
- 优化窗口 08:00–15:00
- 设备 两台容器，各 4 张 Ascend 910B2
- 执行入口 焕新 hx CLI 和目标容器 Shell
- 模型 Qwen3-0.6B、Qwen3-1.7B 后训练权重
- 协议状态 冻结协议未修改，所有候选保持 engineering-only

## 已确认的完整路径

### 采样与搬运

0.6B 的 author_smoke 轨迹包含 987 个有效 Token。当前实现中位耗时为 9.9666 秒，复用 KV 的 linked 路径为 8.2389 秒，追加槽位为 8.3320 秒，分块 copy 为 7.2972 秒，stream 为 7.4294 秒和 7.5353 秒。copy 的一次测量达到 1.366 倍，stream 的两次中位收益约 1.34 倍，Token、完整 FP32 q、Reward、EOS 和输出顺序逐项一致。

1.7B 的 2349 Token 轨迹中位当前耗时为 15.7561 秒。linked 为 15.8572 秒，copy 为 15.8054 秒，stream 为 15.4222 秒，stream 的收益约 1.022 倍。stream 的峰值显存约 4.85 GiB，当前路径约 6.30 GiB。1.7B 不采用 linked，stream 仅作为低显存交接候选。

### 诊断分布重放

候选使用两个独立 graph_sampling 解码器，分别保留初始策略和当前策略的 KV 历史。CPU worker 按原顺序执行 9 列 FP64 归约，所有抽取位置保存全词表概率。

| 模型 | 长度 | 参考秒 | 首次秒 | 首次加速 | 复用秒 | 复用加速 | 精确性 |
|---|---:|---:|---:|---:|---:|---:|---|
| 0.6B | 128 | 15.1195 | 6.2232 | 2.430x | 5.6977 | 2.654x | True |
| 0.6B | 512 | 74.7515 | 35.4551 | 2.108x | 34.0657 | 2.194x | True |
| 1.7B | 128 | 13.7625 | 5.8717 | 2.344x | 5.4440 | 2.528x | True |
| 1.7B | 512 | 65.0222 | 33.1100 | 1.964x | 33.2180 | 1.957x | True |

每项比较包含 9 列 FP64 指标、8 个位置的 p0/p/repeat 全词表字节、完整 q 哈希和固定权重前后哈希。该候选适合正式 H1–H4 诊断，前提是重新更新执行冻结并完成带完整反向的 NPU 集成复审。

### 0.6B 投影梯度合并

folded projection 通过逐位梯度、两臂、异长掩码和重复 VJP 的本地测试。真机速度如下。

| 最大长度 | 原始秒 | limit=8 秒 | 加速 |
|---:|---:|---:|---:|
| 32 | 9.714 | 8.738 | 1.112x |
| 128 | 10.375 | 9.179 | 1.130x |
| 384 | 15.139 | 14.317 | 1.057x |
| 1024 | 23.289 | 27.256 | 0.842x |

limit=4 的 1024 Token 测试为 25.513 秒，约 0.913x。该候选在满长训练路径上变慢，因此不接入正式 learner。

### 1.7B 共享嵌入差异

1.7B 原基线重复探针在同一进程内出现 21 个变化元素，全部位于 tied `model.embed_tokens.weight`，完整梯度相对 L2 为 `4.734007608427405e-7`。四次独立嵌入查表反向的哈希一致，说明差异来自共享查表与 LM head 贡献的累加路径或其调度，而不是采样或 q 漂移。该量远低于冻结门槛 `0.015625`，但逐位确定性尚未建立。该现象保留为诊断事项，不调整通过标准。

### 双机三种子 1.7B 压力

Worker 上三个种子同时运行，采样共用逻辑卡 0，学习分别使用逻辑卡 1、2、3。每个种子完成 8 组、64 响应、全参数 FP32 梯度、SGD、检查点保存、重载和 8 组重放。

| Seed | 训练秒 | 总秒 | 有效 Token | q 校验 | 重放 | 梯度范数 | 更新 L2 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2026121102 | 591.523 | 974.513 | 21796 | 32/32 | 8/8 | 1.324319 | 0.0100010 |
| 2026121103 | 589.366 | 1016.293 | 26714 | 32/32 | 8/8 | 1.237478 | 0.0100010 |
| 2026121104 | 567.667 | 999.119 | 28818 | 32/32 | 8/8 | 1.447303 | 0.0100009 |

三个进程同时运行期间没有出现 OOM、NaN、Inf、q 不一致或恢复失败。单种子总时间中位数约 999.1 秒，最慢种子约 1016.3 秒。该压力结果证明三路并发可以占满 Worker 四卡拓扑中的采样卡和三张 learner 卡。

### 0.6B 配对更新

主机和 Worker 使用同一批行为轨迹、q、Reward 和 Advantage。两臂均完成 12,181 个有效 Token 的一次 SGD，梯度范数为 2.271219，更新 L2 为 0.0100004，混合奖励组为 8/8。检查点保存、FP32 master 重载和 8/8 重放均通过。双机配对工程总耗时为 1006.940 秒。

## 回归与归档

- Windows 工程回归 229 项，227 项通过，2 项 Linux 专项待真机。
- 主机 Linux 回归 179 项，175 项通过，4 项跳过。跳过项均为需要旧归档 research workspace 的 handoff 测试，不是运行错误。
- 新增 paired distribution 本地测试 9/9 通过。
- 新增 parallel diagnostics 本地测试 14/14 通过。
- folded projection 本地测试 4/4 通过。
- 证据包 `acceleration_c.tar.gz` SHA-256 为 `d177a05f90c32bc703a8f66e32ddad4cd460b91fe2cd276f2923520806c32fb8`，596 个成员逐项校验通过，未发现认证字段或私密材料。

## 工程决策

正式训练候选采用 fused sampling 的已有 2.60x–2.88x 采样收益、0.6B 和 1.7B 的 paired distribution 诊断重放、0.6B/1.7B 的 stream 交接作为可选低显存路径。满长 1024 Token 不采用 folded projection。原始 raw 与 centered 完整序列 VJP 不合并。1.7B tied embedding 的 `4.734e-7` 差异单独记录，继续沿用原 FP32 累积和冻结门槛。

所有正式接入都需要新的代码提交、Linux NPU 集成复审和 Execution Freeze。当前优化结果支持继续准备正式实验，不代表已经完成正式六条件训练或 H1–H4 统计。

### 1.7B tied embedding attribution follow-up

The complete four-microbatch, eight-segment attribution probe found five native repeated-backward mismatches across 32 checked pair-segment cases. They occurred at pair/segment positions 0/3, 0/5, 2/2, 2/5 and 3/6. Every mismatch was confined to the tied embedding/head parameter path. The deterministic embedding mode had no mismatch in all checked cases, and every deterministic reconstruction was exact. Native and deterministic modes had the same autograd edge order.

This is evidence that a deterministic embedding accumulation mode can remove the observed `4.734e-7` repeat difference. It has not yet been timed on a full learner step and is therefore not enabled in formal training. The frozen `0.015625` gradient threshold remains unchanged.
