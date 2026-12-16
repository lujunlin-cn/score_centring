# 重放采样器输出与完整中心化的关系

Milad Aghajohari 等，*Sampler Replay: Train The Sampler Not The Trainer in Reinforcement Learning with Verifiable Rewards*，arXiv:2611.41862v1，2026-11-30。核读第 1、4–5、11–13 页。[原件](../references/papers/aghajohari_2026_sampler_replay.pdf)

- 第 4–5 页定理 1 将固定前缀、完整 softmax、相同优势时的全词表中心化和重放采样器 logits 联系起来。在 learner 的 Jacobian 下得到对应的居中分数。
- 该关系没有替换网络内部状态的导数。第 11 页讨论了不同重放深度的层级梯度方向。实验对象和本项目的同题八回答完整参数内积不同。
- 本项目使用 detached 采样概率的全词表实现。把它重述为使用采样器概率或 logits 重放已有直接先例。若要主张与原策略梯度的关系，仍须说明访问分布和 Jacobian 的选择。[本项目同权重复核](../experiments/EXP-002/v1.1/review/group_evidence.md)
