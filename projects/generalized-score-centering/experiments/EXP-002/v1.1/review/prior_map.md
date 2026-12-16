# 研究路线与先例的最小差异

2026-12-16 · TASK-043。核对范围为本表所列原文位置、[分方向审计](original_claims.md)、[此前查重](../../../../literature_notes/novelty_audit.md) 及[原始矩阵](../../../../literature_notes/paper_matrix.csv)。本表为项目判断，假说与研究路线待研究者决策。文献页码按各自核读的版本，技术笔记与研究论文分别注明。

| 可能写进论文的句子 | 原文中已经给出的内容 | 当前处理 |
|---|---|---|
| 所有奖励保持约束下分数唯一 | Parmas–Sugiyama 定理 2 给出似然比估计唯一性。把局部策略指数倾斜后得到中心分数。Tian 笔记第 26 页有同切向重参数化。[原稿核对 §2.1](original_claims.md) · [笔记证据](../../../../literature_notes/tian_2026_error_analysis.md) | 作基础引理。限定反馈后，非线性逐步形式和剩余加性项可进一步分类 |
| 对称无偏组估计器可以写成同伴修正 | Hoeffding 定理 1A 和式 (1.2) 给矩约束族的完整表示。Spiess 作者稿引理 1 另给留一回归形式。[原件与映射](../../../../literature_notes/hoeffding_1977_completeness.md) | 直接推论。考察未知公共偏移的一阶和二阶稳健要求能否给出新的风险限制 |
| SC 在组均奖下仍可能改变梯度 | Han 与 Hu 命题 10、11、14、15 已区分公共中心与路径相关中心。SC 原文式 (3)–(5) 已知条件协方差。[Han](../../../../literature_notes/han_2026_baselines_sc.md) · [SC](../../../../references/papers/marek_2026_score_centering.pdf#page=5) | 本项目的 6.3523 倍是同点数值，不能把该等价或其失效作为首创 |
| 完整最优基线包含跨 token 项 | Keane–Gao 定理 1、OTB 式 (29)–(30)；Zhao 附录 A.2 的构造与 P5a 可逐样本对应。[跨项核对](original_claims.md) · [Zhao](../../../../literature_notes/zhao_2026_variance_optimal.md) | 先验证实际可估的增量。宽类闭式解依赖真梯度，仅作为理论边界 |
| 蒙特卡洛中心条件无偏 | Bai 等命题 C.15 对固定已采回答作条件期望，附录 C.3.2 给出矩界。[RSC](../../../../literature_notes/bai_2026_regularized.md) | 重点审查固定可见量下的必要性、稀疏重复与返回预算 |
| 精算头部和抽样尾部 | Zhang 的技术文章 §3.5；Tian 与 Claude 研究笔记式 (44) 及后文已有单前缀方差公式。分层代价与整数分配也有先例。[技术笔记与网页](../../../../literature_notes/tian_2026_error_analysis.md) | 固定日志下的完备性证明属于标准工具。要守住的候选差异是带真实采中概率、自适应查询的上下界 |
| 共享节点合并后按方差分配 | Bourigault 等 §3 式 (4)–(8) 对可重复查询的条件核合并影响，再推渐近 MSE 与分配。其目标为 CVaR。[原文](https://arxiv.org/pdf/2609.38096v1#page=3) | 需论证有限样本、具体日志和辅助观测约束带来的新增判别 |
| 序列中心、训练器与采样器的关系 | Zhang 的 SeqSC 处理未来权重，Aghajohari 等定理 1 已证 logits 重放与全中心对应，Liu 等 12 月 14 日预印本研究 drift 与策略距离。[序列权重](../../../../literature_notes/zhang_2026_sequence_level.md) · [重放](../../../../literature_notes/aghajohari_2026_sampler_replay.md) · [距离](../../../../literature_notes/liu_2026_drift_distance.md) | 报告策略距离与权重集中度。当前数据无法把参数移动单独归因于训练滞后 |
| 能量加权留一和均匀留一的精确方差 | Huang 等式 (31)、(81) 已用能量留一；Han、Gong 已给 U 的有限样本方差。Du 的笔记式 (14) 已保留拟合代价与共享协方差。[基础证据](../../../../literature_notes/novelty_audit.md) | 增量候选为明确给定信息下的可达风险集合、固定动作见证和识别极限 |
| 同伴方向修正可以降方差 | RODEO 附录 B 式 (16) 可嵌入该局部修正，回归方向与 Kakade 兼容函数逼近有关。[逐式映射 §7](directional_control.md) | 候选增量为稳健阶数与完整规则类的精确权衡。两个同组估计器的实测效果仍弱 |

## 阅读边界与复核

- 本轮另归档 4 篇 arXiv 论文、1 份技术报告、1 份作者稿和 1 个两页原刊节选。按上表和各卡所列范围核读。网络文章与其他论文保留直达原文链接。[arXiv 清单](../../../../references/paper_sources.json) · [其他原件及页数](../../../../references/other_sources.json)
- 需要再寻找的直接先例包括有预算的条件分布查询、部分反馈下期望条件协方差的极小极大风险、带矩约束的高阶稳健估计、条件方向未知时的半正定部分识别。当前未获得先验首创性证明。研究者若选择其一，宜把该命题与最强同构结果交给 Claude 独立反驳。
- 自采正确率、方差、目标偏移、主路径下的条件均方误差和训练用时具有不同单位。若以理论为投稿方向，建议在新任务上预先写出有机会失败的预测，明确已有文献在同条件下给出的结论和本项目多出的信息。[ICML 贡献类型](https://icml.cc/Conferences/2027/ContributionTypes)
