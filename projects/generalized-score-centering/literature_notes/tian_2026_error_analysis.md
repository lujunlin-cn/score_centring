# 单前缀风险公式与头尾估计的技术先例

Fei Tian 与 Claude，*An Error Analysis of Off-Policy LLM RL Updates, Starting from Score-Function Centering*，2026-10，公开研究笔记，按技术报告处理。核对第 18、26、29、39、41、43–44、58、61 页及其公式。版本见来源清单。[原件](../references/papers/tian_2026_error_analysis.pdf) · [文件核验](../references/other_sources.json)

- 第 26 页式 (31) 后的局部策略用行为概率与 learner 新旧概率比构造。零点导数是行为中心分数。将 TIM 下单点的 SC 改写成局部同策略分数已有先例。
- 第 41 页 §9.1 及附录 A.15 已处理均匀留一的共享组协方差。第 43–44 页 §9.4 式 (44)、附录 A.14 给出独立中心采样的额外方差，头部精算后变成尾质量平方乘尾分布的条件协方差，再乘优势二阶矩和样本量倒数。第 29 页 §5.6 还讨论了按长度考虑优势平方。
- 第 18 页的方差讨论限于单前缀。第 61 页附录 C.1 说明采中尾部动作的概率可见。比较起点应包括已有全词表、头部近似、独立候选和分层尾抽，不将尾部方差公式作为独立首创。
- Yihua Zhang 在 2026-10-08 的作者网页 §3.5 式 (117)–(122)、§3.6 给出头部精算、尾部分层抽样和稀疏回传。所读网页 HTML 的 SHA-256 为 abedd20ea8b768afb28a3ad424e1392f3266f8e2274f7493cc4d32192cf79e45。网页中的带概率接口比只给辅助 token ID 提供更多信息，后者的可达界需另证才能外推。[作者原文](https://normaluhr.github.io/en/p/score-function-centering/)
- 按根号代价分配和离散边际下降属于经典分层抽样。Tommy Wright，2014 Census RRS2014-07，正文第 3–5 页式 (4)、(7)–(12)、Algorithm I。将各层的 $N_h S_h$ 对应到 $|A_h|\tau_h\sqrt{v_h}$ 即得到本任务的分配问题。[研究报告](https://www.census.gov/content/dam/Census/library/working-papers/2014/adrm/rrs2014-07.pdf#page=5)

项目可独立审查的增量包括固定已见组及采中概率时哪些未知节点仍能改变更新，以及稀疏重复与有预算查询产生的可识别性限制。对真实语料的尾质量、查询实现和通信开销仍缺测量。[本项目的预算推导](../experiments/EXP-002/v1.1/review/center_budget.md)
