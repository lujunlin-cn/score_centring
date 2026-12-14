# EXP-002 v0.6 在昇腾 910B2 上可借鉴的 DeepSeek 优化

2026-12-14 北京时间。本文用于工程候选选择。外部实现以链接内的提交为准，下面的耗时收益均待本项目同卡对照。门禁以 [v0.6 规格](../spec_v0_6.md) 和 [冻结记录](../protocol_freeze.md) 为准。

**首测 1.7B Learner 的小矩阵提交开销。** 在同一张卡上对照 32 位置块内的八次原形状输入梯度矩阵乘法和一次图重放，保留每次乘法、输入排列与舍入点。若设备在等主机下发，图重放有机会直接缩短反向。若时间主要落在设备计算或读权重，转测有序 KV 反向与投影算子。只有 Sampler 交接进入整步关键路径，才优先处理概率搬运。

## 官方实现与适用范围

| 项目 | 官方代码说明了什么 | 适合本轮的做法 |
|---|---|---|
| DualPipe | DeepSeek-V3 在流水线内重叠前反向和专家通信，区分输入梯度和参数梯度。公开示例以 CUDA 为目标，模块需自定义重叠方法。示例调度表给出相对 1F1B 的两倍参数存储。[论文 §3.2.1 图 4–5](https://arxiv.org/pdf/2412.19437#page=12) · [实现及回退分支](https://github.com/deepseek-ai/DualPipe/blob/030ce4325f4ebeb437da4ebc6d00a70469dd58ae/dualpipe/dualpipe.py#L121-L129) · [调度表](https://github.com/deepseek-ai/DualPipe/blob/030ce4325f4ebeb437da4ebc6d00a70469dd58ae/README.md#L25-L51) | 先拆开测 dX 和 dW，复用已有独立训练臂、种子和行为采样的并发。八段反向共享完整前缀图，不能套用八个独立流水线微批的气泡公式。 |
| DeepEP 与 DeepEP-Ascend | DeepEP 主库面向 CUDA、NCCL 及 Hopper 或更新 GPU。独立昇腾库要求 950 A5，验证栈为 950DT。EP 主路径处理 MoE，PP 和 Bucket 仍为实验接口。[主库](https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/README.md#L51-L63) · [昇腾要求](https://github.com/deepseek-ai/DeepEP-Ascend/blob/f5ea3045ba7f5c181b10f804f1eabd572db7b431/README.md#L26-L36) · [接口状态](https://github.com/deepseek-ai/DeepEP-Ascend/blob/f5ea3045ba7f5c181b10f804f1eabd572db7b431/README.md#L64-L80) | Qwen3 Dense 无专家分发。借用事件完成后再消费、缓冲区在最后一次读取后才回收的做法，使用现有 torch_npu 流和事件。 |
| DeepGEMM-Ascend | DeepSeek 官方昇腾移植版支持 BF16、FP8、FP4。文档列出 950 系列和 CANN 9.3.0，BF16 设备实现使用浮点累加片，部分输出分支使用原子加。[环境](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/README.md#L18-L30) · [累加实现](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/deep_gemm/include/deep_gemm/bf16_gemm.hpp#L55-L84) | 借用按真实矩阵形状、访存和尾块选参数的方法。保留本地 BF16 运算、逐次舍入与八段 FP32 累积。仅凭 BF16 输入类型不足以认定数值一致。 |
| DeepInfer | 本文指 deepseek-ai/DeepInfer 官方离线推理引擎，支持模型列出 DeepSeek-V4.1-Flash，硬件列出 SM100 及配 aarch64 的 950。批次不变与确定性采样使用专门配置。[模型、平台与确定性设置](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/README.md#L3-L36) · [实际测试](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/tests/models/test_batch_invariant.py#L88-L105) | 迁移图分桶、异步交接和批次不变性测试。继续使用本项目逐对 Generator 与全词表 FP32 multinomial。上游比较 Token 和部分 logprob，本项目还需比完整 q。 |
| FlashMLA | 昇腾支持路径面向 950 的稀疏注意力。所查提交的解码接口要求量化 KV 和 512 维，稠密 MHA 绑定仅有 CUDA，稠密反向要求 Q 与 KV 头数相等，dQ 缺少逐位确定性保证。[平台](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/README.md#L71-L96) · [解码约束](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/flash_mla/flash_mla_interface.py#L78-L113) · [稠密反向](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/flash_mla/flash_mla_interface.py#L430-L450) | 本地两模型为 16 个 Q 头、8 个 KV 头、每头 128 维的 GQA。复用分块、缓存布局和固定归约路径的做法，直接测本地有序 dK、dV 核。[本地布局](triton_kv.py#L5-L21) · [MLA 原理 §2.1](https://arxiv.org/pdf/2405.04434#page=5) |

以上官方平台说明只覆盖各自版本。910B2 的候选通过本地原有 PyTorch、torch_npu、Triton 入口单独验证。950、B200 或 H800 上的吞吐数字不能用于推算本轮工期。

## 真机试验顺序

### 1. 分清主机下发、矩阵乘法与注意力耗时

先给 1.7B 的 128 位置工程轨迹录一次短时间线，标记预填充、分块前向、损失、八段反向、累积和同步。按设备流时间线量出空隙，并记录矩阵乘法、KV、RMSNorm、拷贝各自的设备工作时间与主机调度次数。多流重叠按关键路径统计。性能计时另跑一遍关闭采集的同输入对照。原始文件包括 trace_view.json、kernel_details.csv、operator_details.csv 和 step_trace_time.csv。[昇腾分析文档](https://github.com/Ascend/pytorch/blob/0df8388e58ad41fe8b7ecef3ed852a5c2a5deec0/docs/en/developer_notes/ascend_pytorch_profiler_user_guide.md#L625-L636)

1.7B 满长微批宽度 2，0 号位置来自预填充。八段各 128 个位置，每段有 4 个解码块，首段首个响应位置由预填充产生，因此它的四块长度为 32、32、32、31。完整因果反向至多遍历 4 × (1 + … + 8) = 144 个解码块。用 28 层、每层七个投影、每块八次小矩阵乘法估计，dX 上限为 225,792 次 Python 层 mm 调用，已排除输出头和预填充。实际计算图会裁去部分无依赖分支。只捕获满 32 位置的块时，136 个完整块最多省去 136 × 28 × 7 × 7 = 186,592 次独立的 mm 下发。图重放依然执行原矩阵运算，还会引入输入输出复制，调用数仅说明值得测量的规模。[切块](block_replay.py#L16-L29) · [反向分段](../code/objective.py#L94-L112) · [dX 分块](input_shapes.py#L17-L37) · [投影配置](accelerated_learner.py#L45-L72)

| 同卡对照 | 只改变一项 | 需要观察的现象 |
|---|---|---|
| 当前 dX → 固定形状图 | 先选出现频繁的一类投影。在非默认流预热后，把原时间主序排列、八次 8 行 BF16 mm、拼接及还原布局一起捕获。31 位置尾块及更短输入保留原路径。 | 比较输入复制、重放、输出独立副本合计耗时，核对逐位 dX、图占用、冷启动与稳态。 |
| 当前 RMSNorm → 现有图候选 | 在相同 dX 控制下测原来逐位置的 FP32 mean 与 sum，单独归因。 | 对照已有 [graph_norms.py](graph_norms.py#L23-L62) 和 [探针](probe_graph_norms.py)，保留原 reduction 顺序。 |
| 原有序 KV → Triton 有序 KV | 对同一 1024 位置输入，使用 [probe_kv_gradient.py](probe_kv_gradient.py#L16-L91) 的 --eager-kv 与候选路径，各用独立输出目录。 | 比较完整 VJP 时间、峰值显存、全参数差、SGD 及恢复。若单核提速在完整微批被复制或调度吞掉，按整步结果取舍。 |

图重放使用稳定的权重地址、设备、流和输入形状。权重由同址 copy_ 更新时，验证重放读取更新后的数值，换址时重建。每次重放的输出在下一次覆盖前应释放或复制，避免后续段误读。只向静态槽复制输入，防止逐次复制整个权重。关注每个权重单独建图的常驻开销。这个候选结合了 DeepInfer 的重放管理和 DeepGEMM 的小 M 代价拆解。[DeepInfer 捕获与重放](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/deepinfer/worker/cuda_graph_runner.py#L115-L155) · [DeepGEMM 形状代价](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/csrc/jit_kernels/heuristics.hpp#L466-L525) · [昇腾图的地址约束](https://github.com/Ascend/pytorch/blob/0df8388e58ad41fe8b7ecef3ed852a5c2a5deec0/docs/zh/developer_notes/npugraph.md#L5-L14)

### 2. 只在采样交接阻塞 Learner 时增加拷贝并发

当前实现逐对保留四条随机流，每 16 步检查 EOS，完成后同步取回整对 q，随后已有 CPU 线程判分和校验。先记录各组生成结束、拷贝结束、判分结束与 Learner 就绪时间。若 q 拷贝位于关键路径，按 64 位置单独试双缓冲。宽度 2、词表 151,936、FP32 时，每槽 77,791,232 字节，两个独立槽合计 148.375 MiB。满长 8 条响应的 q 共约 4.64 GiB，双缓冲只约束中转内存，仍须计入完整 q 的保存和 B 臂读取。[采样](fused_behavior.py#L102-L166) · [判分](fused_rollout.py#L71-L123) · [词表和抽样](../code/policy.py#L12-L52)

计算流写完一块，复制流等生产事件，再异步复制到可用的锁页缓冲。CPU 等单块完成事件后计算摘要、校验和组装，最后一个消费者归还槽位。保留每对原始内存次序、有效长度、EOS 后原有填充规则、全词表 q 和随机数消费次序。检查极短、满长与异长组合，比较每对 Token、完整 q 及有效行摘要、Reward 和 Advantage。跨臂只在两边已持有相同内容时用摘要核对。[DeepInfer 图外完成事件](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/deepinfer/worker/target_sampling_cuda_graph_runner.py#L97-L131) · [DeepEP 事件和张量存活期](https://github.com/deepseek-ai/DeepEP-Ascend/blob/f5ea3045ba7f5c181b10f804f1eabd572db7b431/deep_ep/utils/event.py#L9-L52) · [昇腾事件 API](https://github.com/Ascend/pytorch/blob/0df8388e58ad41fe8b7ecef3ed852a5c2a5deec0/torch_npu/npu/streams.py#L28-L79)

### 3. dX 与 dW 重叠只在时间线上有可利用空隙时实施

DualPipe 示例将权重梯度加入延迟队列，先返回输入梯度。当前实现已允许分开选择计算方式。若时间线显示 dX 与有序 dW 的资源冲突较小，可先在单一投影、单一段内试一项在途 dW，按依赖操控事件。逐层保证后块的 dW 先入有序累积链，完整保留本段的激活和上游梯度。段末排空并校验所有参数，再按原序做 FP32 累积。若延迟工作抬高显存峰值或争用加剧，保留串行路径。[Zero Bubble 论文 §2](https://arxiv.org/pdf/2401.10241#page=3) · [DualPipe 示例](https://github.com/deepseek-ai/DualPipe/blob/030ce4325f4ebeb437da4ebc6d00a70469dd58ae/examples/example_dualpipe.py#L15-L34) · [队列](https://github.com/deepseek-ai/DualPipe/blob/030ce4325f4ebeb437da4ebc6d00a70469dd58ae/dualpipe/utils.py#L8-L33) · [本地投影依赖](triton_projection.py#L15-L43)

## 结果判读与交接

- 在 author_smoke 对照，独立记录冷启动、预热、稳定态前向和八段反向、每组交接、SGD、显存峰值和整步墙钟。固定同一工程输入、设备、并发度与测量边界。记录各次原始值与中位数，探针校验及外部读取单列。正式执行前按协议独立审查并冻结所选实现。
- 与现有工程探针相同，在初始同权重下比较完整 FP32 q 哈希和逐位置损失，检查全参数有限非零、相对 L2 ≤ 0.015625、标量等价误差 ≤ 1e−12、同形概率和归一误差 ≤ 2e−6。训练产生策略移动后，使用相同当前权重对照优化与原路径，固定行为 q₀ 仍取原始 Sampler。验证全局有效 Token 分母、裁剪、FP32 master、SGD、原子检查点和恢复。每个候选失败都保留原始证据。[对照入口](probe_block_grad.py#L119-L204) · [更新与恢复](../code/recovery_gate.py#L22-L117)
- 按整步关键路径估算加速。若可优化部分占比为 f，单项加速 s 倍，其他成本不变时总加速为 1 / (1 − f + f / s)。例如占比 20% 的算子即使加速 2.5 倍，整步也只有约 1.14 倍。以 80 秒降至 15 秒为情景，即使完整消除一项工作也需覆盖 81.25% 的原时间。尚需真机时间线和完整微批实测，以上仅作工程选择依据。
