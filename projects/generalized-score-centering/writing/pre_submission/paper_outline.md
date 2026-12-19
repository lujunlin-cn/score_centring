# Paper outline and evidence plan

## 论文定位

候选贡献类型为 **Theory**，实验部分承担固定轨迹的模型验证和边界诊断。主张必须写成受限接口下的条件定理、容量证书、Gram 风险的部分识别和跨随机支持反例。论文不能把固定快照恢复误写成真实多步训练收益。

## 1. Introduction

要回答的问题是：当生成端和学习端只共享受限的 sampled-label 信息、有限可逆消息和固定梯度观测时，哪些 Score Centering 风险量可识别，哪些不能由奖励和局部梯度能量决定。

证据入口：

- 原研究问题和假设：`research_proposal.md`、`idea.md`。
- 负结果与适用范围：`experiments/EXP-002/v1.1/runs/RUN-002/result_audit.md`。
- 受限接口理论：`experiments/EXP-002/v1.5/theory/joint_boundary.md`。

## 2. Problem and information model

必须先定义发送端看到什么、接收端能查询什么、消息是否可逆、概率是否仅对已采中标签公开、随机位是否计费、风险目标是标量分数、固定梯度还是完整训练更新。把固定轨迹、随机支持和多步 SGD 分成三个不同对象。

证据入口：`experiments/EXP-002/v1.5/theory/interface_definition.md`。

## 3. Theory

### 3.1 Sampled-label 受限接口

陈述逐支持无偏条件时，写明整个概率表上的逐表无偏、平方可积、完整 `(S,K,L)` 观测和 `n>=3,m>=2`。不要把观察到的 support 内条件均值称为完整词表均值。

### 3.2 可逆消息容量

给出 `V=151936,n=6,m=24` 的 95 bit `L` 证书和 96 bit `(K,L)` 证书，说明 96 bit 上限只对冻结通道、解码目标和成本模型成立。

### 3.3 固定轨迹 Gram 风险

给出固定 sampler rows、reward coefficients、learner 和线性 VJP 下的恒等式。说明 12×12 Gram 识别记录方向的 realized risk，潜在条件风险只部分识别。

### 3.4 跨随机支持反例

用精确二元反例证明跨支持合并可能失去充分性。保留网格回归和精确证书，明确这不是对所有更强接口的下界。

### 3.5 直接先例和创新边界

把 Rao--Blackwell、条件化、概率揭示样本、有限消息量化、稀疏蒸馏、跨 Token baseline 和 control variate 列为先例。创新表述只保留它们在同一受限 sampled-label、固定可逆消息、全参数 Gram 风险和跨支持失效条件下的联合边界。

## 4. Empirical protocol

### 4.1 0.6B fixed-track evidence

RUN-003 的 C23 对 MC6 等组均方恢复误差下降为 30.0944%，配对 bootstrap 区间 24.3003%–37.2395%。这只支持固定 Qwen3-0.6B 快照和固定支持下的描述性预测。

### 4.2 1.7B confirmation

假定 R16 三种子满足 v1.5 所有停止和成功标准时，报告它作为跨模型固定轨迹确认。必须同时给出每种子、两条数值路径、混合组数、bootstrap 有效数、Gram 恒等式残差、概率一致性和恢复收据。即使通过，也不能写成 SC 多步训练收益。

### 4.3 14B

14B 只用于在预先声明的独立模型规模上复验固定轨迹边界，或在另行批准的匹配 SC/A 训练协议下检验学习效应。不能把 14B 作为理论定理的必要条件。

## 5. Results organization

正文只引用已通过 GPT Result Audit 的表。所有失败、未决、未覆盖和平台告警放入附录和 limitations。原始 JSON、CSV、日志和代码保留在 `experiments/`，不复制成可编辑的第二份数据源。

## 6. Discussion

需要明确回答：

1. 奖励和局部梯度能量何时足以判定风险，何时只能给上下界。
2. C23 的 `23/24` 是条件计数残差的比例，不是完整梯度方差比例。
3. Gram 风险识别需要固定轨迹和覆盖条件，不能外推到未记录方向。
4. 0.6B 和 1.7B 的固定轨迹证据不等于真实训练收益。
5. 受限接口和成本模型改变时，结论必须重新证明。

## 7. Limitations and reproducibility

列出 finite precision、概率量化、解码失败、随机位成本、平台恢复、GDN/模型结构差异、任务分布和 prompt 限制。附录给出一键测试、代码 SHA、模型和 tokenizer SHA、数据 SHA、执行设备和完整命令。
