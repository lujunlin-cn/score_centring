# EXP-002 v0.5 全量预实验

2026-12-13，北京时间。Human 批准双容器合计最多 8 张 910B2，Qwen3-0.6B 与 Qwen3-1.7B 后训练版。按本版、[v0.4](../v0.4/spec_v0_4.md)、[v0.3](../v0.3/spec_v0_3.md) 和 [v0.2](../spec_v0_2.md) 依次优先。保留 [EXP-001](../../EXP-001/result_audit.md) 对局部和完整统计量的区分。运行编号 RUN-001。

## 0 数据和接口

固定 martin-marek/score-centering 提交 `fdca22b19793babdf08e33e5ba51537e82cbed2f` 的 envs/countdown.py。独立实现 Random(0)，按顺序生成 20000 道题，每题最多 200 次，四个 1..100 的数、四则、目标 1..1000。逐行核对数字、顺序、目标、表达式。用 AST 和 Fraction 核对可解性，记录原有 Reasoning Gym 22000 条与作者全集的哈希、分布、重复及交集。语义 ID 为紧凑 JSON [sorted(numbers),target] 的 SHA-256。完整来源只读，工作索引分别切分。

- RG 使用 v0.4 原训练、测试，验证集旧 0..31 隔离，32..63、64..95、96..127 分别用于 Stage 1、2、3，128 用于工程冒烟。索引从 0 开始。
- 作者集保留首个语义 ID，排除与全量 RG 重合题，按 SHA256(`2026121101:split:` + ID) 升序，依次 32 筛选、32 消融、32 确认、1 冒烟、1000 测试、剩余训练。双模型同源同题，开发、确认、训练与评测语义互斥。冒烟与压力测试使用独立题。
- A/C 采用 v0.4 首轮单 user，数字以逗号空格连接，完整输出为裸表达式。B/D 使用下方文本，数字用 Python 列表表示。上游 instruction 在 Using 前含一个 ASCII 空格，Human 明示文本优先，模板差异及摘要入清单。各自官方聊天模板，add_generation_prompt=True、enable_thinking=False，提示至多 512 token。

```text
You are a helpful assistant. You first thinks about the reasoning process in the mind and then provides the user with the answer.
```

```text
Using the numbers {numbers}, create an equation that equals {target}. You can use basic arithmetic operations (+, -, *, /) and each number can only be used once. Show your work in <think> </think> tags. And return the final answer in <answer> </answer> tags, for example <answer> (1 + 2) / 3 </answer>.
```

标签接口仅取最后一个完整、区分大小写的 `<answer>...</answer>`，末尾未闭合标签跳过。按原 AST、Fraction、数字多重集核对。输出互斥类别 format、expression（含除零）、numbers、math、correct，保留细分原因和截断。只对正确给 R=1，其他 0。统计 R 使用 0/1，训练优势用 2R−1 再减组均值。首个 EOS 151645 计入响应 token，其后排除，1024 截断。全词表 multinomial、温度 1、无惩罚、HF eager 增量缓存、BF16 模型和 FP32 q。

## 1 筛选和 2 条件消融

每个模型每格 32 题 × 8，筛选 2048 条，共同提交并行固定设计，关闭梯度和更新。A、B 为 RG，C、D 为作者集。每题一次 batch 8，按紧凑 JSON [2026121102,阶段名,语义 ID,0] 的 SHA-256 前 16 个十六进制字符取低 63 位，阶段名为 screen 或 ablate。题序、种子与 batch 形状在同源 Prompt 和模型间配对。记录逐响应原文、token、有效 q 字节摘要、五类结果、组内优势、长度、截断、混合组、8 条 token 完全相同的坍塌率、全对和全错组。

每模型主指标为准确率，辅助为混合组率。数据主效应 ((C−A)+(D−B))/2，提示主效应 ((B−A)+(D−C))/2，交互 (D−C)−(B−A)。按题组 1000 次有放回重抽，RG 与作者集独立抽样，同源配对，PCG64(2026121102)，2.5% 和 97.5% 百分位区间，样本标准差。用主效应绝对值比较幅度，给出方向与不确定性。

通过停止检查后，若任一模型准确率 Prompt 主效应 ≥0.05 或区间下界 >0，双模型在作者独立消融题各 32×8 测 P0 无推导裸答、P1 无推导标签、P2 推导裸答、P3 推导标签。相同中性 system、相同任务描述，分别替换推导和答案要求。P2 只取闭合 think 后完整后缀。其余按接口判分，消融四格共用重抽索引，仅作解释。未触发时记录原因。候选只看筛选，优先 D、B、C、A，要求两模型同一格均 ≥13/256 且 ≥7/32 混合组。无共同候选时终止进入确认。

## 3 独立确认和工程门禁

候选在各自全新 32 道题各 8 次，仅一次机会。各模型须同时正确 ≥13、混合 ≥7、参考与证明全对、各目标在真实混合组上有限非零全参数梯度、训推一致。按 v0.4 完成 batch 1/2/4/8 与长 32/128/512/1024 的全词表检查，最大坐标与行归一误差各 ≤2e−6。按原阈值复测分段反向和 FP32 累积及微批 8/4/2/1 同形 OOM 回退。以该宽度按 [2026121102,"reward",ID,offset] 派生确认种子。成功后用隔离副本验证真实 SGD 和恢复，原始初始点用于正式训练。

## 4 训练与统计

种子 2026121102 至 2026121104。先 0.6B 三个 A/B，再 1.7B 三个 A。每种子 64 次更新，每次 8 组每组 8 条，共 24576 条训练响应。固定初始 q0。两臂共用同批轨迹、detach 的 q、奖励、优势，独立 FP32 master、梯度及 SGD。A 为选中 log p，B 减全词表条件期望，损失按所有有效响应 token 总数全局归一，裁剪 1，LR 0.01，Momentum、Weight Decay、KL 与熵系数 0。每 8 步原子配对保存，核对 SHA-256、历史、权重、优化状态、重放 token 与 q 哈希。分别保存初始、16、64 和恢复点，独立模型种子目录。

继承 H1 非零 TIM 时原始条件均值和精确中心化残差，H2 完整参数跨 token 能量，H3 局部与完整方差最优基线差，H4 较大模型复测。保留 v0.3 lag 0/16/64 和 0/64、64 测评题、其后 32/16 诊断组、8/4 局部组逐响应四段 HT、完整梯度、奖励加权跨项、KL、TV、log-ratio、准确率、坍塌、梯度范数和参数更新。主要效应 0.6B A lag64 的 mean(R C_hat)/mean(E_full)，实际界限 0.05。分别报告 B_local、B_full、均值基线及留出方差。每种子分层组配对 Bootstrap 1000 次，每次校准重拟合，报告点估计、标准差、95% CI、效应量和种子间均值与标准差。局部小样本仅探索，无变异或非正分母按继承定义标记。

## 放行和停止

按阶段冻结执行入口及输入。先实现、单测、Smoke、GPT 独立审查，再按已审查的提交与执行清单运行。正式训练还须单独冻结确认、恢复证据及代码。零奖励按完整判定单位检查（筛选和消融为每模型每格 256 条，确认为每模型 256 条，训练为一次更新的 64 条，在 SGD 前检查）。同批并行的固定对照在共同屏障上判门禁，任何格全零立即锁住本阶段，保留全组失败证据。任一梯度 NaN/Inf、概率不一致、恢复失败、A/B 轨迹不一致立即停止，封存现场。禁止重选样本、格式重试、修改指标或门槛。仅六条件、统计与审计齐备可 COMPLETE。报告与审计记录阶段范围及 EXP-003 决策依据。
