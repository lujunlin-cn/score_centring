# EXP-002 v0.4 · Qwen3 后训练版

2026-12-13，Human 指定两容器各四卡，改用 Qwen3-0.6B 和 Qwen3-1.7B 后训练权重。此版本继承 [v0.3 协议](../v0.3/spec_v0_3.md) 和 [原始要求](../v0.3/requirements.txt)。下列版本变更优先。

- 两个初始策略分别加载 `/root/work/filestorage/models/Qwen3-0.6B` 和 `/root/work/filestorage/models/Qwen3-1.7B`。核对配置、词表、模板、权重和分片索引的 SHA-256。使用对应 tokenizer 的官方聊天模板、`enable_thinking=False` 和首个 tokenizer EOS（`<|im_end|>`，151645）。报告按后训练权重标识初始化和结论范围。初始检查点指更新前参数。
- 复用原 22000 道有理数求证的 Countdown 题、索引、分区和 VCPO 对照。逐题复核并分别按两套后训练分词器渲染。训练集 20000、验证集 1000、测试集 1000。其他解压资产独立存放。
- 代码根 `/root/work/hajimi2026`。共享盘 `/root/work/filestorage` 下分设 `models`、`datasets`、`benchmarks`、`ckpt`。双机预检节点 0 负责 0.6B，节点 1 负责 1.7B，各自使用四个容器逻辑设备。保留单机八卡入口。

沿用 H1 至 H4、A/B 与 A 分配、采样规则、种子、优化器、训练顺序、统计方案及所有通过和停止条件。重新执行概率、梯度、奖励、恢复门禁。正式执行另行记录代码审查及 Execution Freeze。
