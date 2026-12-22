# ICML 2027 主会初投稿规范

TASK-060 · 2026-12-22 核对。写作定位为主会研究论文，建议选 **Theory** 贡献类型。当前为作者审阅准备阶段，工作文件与匿名论文分开。

## 2027 年官方要求

| 事项 | 当前规则与落实方式 | 依据 |
|---|---|---|
| 投稿与时间 | OpenReview。建议在 2026-12-31 AoE 前建好账户。摘要截至 2027-01-14 23:59 AoE，即北京时间 **1 月 15 日 19:59**。全文和补充材料截至 2027-01-22 23:59 AoE，即北京时间 **1 月 23 日 19:59**。摘要截止前填入完整标题、摘要和作者名单，此后只能调整作者顺序。 | [CFP · Important dates / Author instructions](https://icml.cc/Conferences/2027/CallForPapers) |
| 费用和审稿 | 标准投稿费 20 美元，按作者与机构条件可申请减免。1 月 28 日 AoE 为付费或获准豁免期限。两阶段评审，首轮由 AC 判断是否送完整评审，拟首轮拒绝须经 SAC 确认。 | [CFP · Submission fees / Two-stage reviewing](https://icml.cc/Conferences/2027/CallForPapers) |
| 版式 | 当届 LaTeX 盲审模式，单一 PDF，初投稿最大 50 MB，正文至多 8 页。影响声明、AI 披露、参考文献和附录在正文之外。录用稿正文 9 页、文件 20 MB。附录与补充材料由审稿人选择阅读，主定理、关键假设、主要反例及核心证据放正文。 | [作者指南 · Format](https://icml.cc/Conferences/2027/AuthorInstructions) · [样例](https://media.icml.cc/Conferences/ICML2027/styles/example_paper.pdf) |
| 摘要与引用 | 标题实词首字母大写。摘要一段，模板建议 4–6 句。作者年份制，natbib 配合 icml2027.bst，按第一作者姓氏排序。文献逐条核实题名、作者、版本和证据位置。 | [当届模板 · Abstract / Citations and references](https://media.icml.cc/Conferences/ICML2027/styles/icml2027.zip) |
| 匿名与补充材料 | 双盲，省略身份、致谢、资助号及实名仓库链接，自引尽量用第三人称。补充稿、代码和数据均匿名化。代码可交 ZIP、PDF，或将匿名且截止后固定的分支链接写在 ZIP 内独立文本文件。录用后原投稿和补充材料会公开。 | [作者指南 · Double-blind / Supplementary material](https://icml.cc/Conferences/2027/AuthorInstructions) |
| 伦理与影响 | 单列 Impact Statement，置于参考文献之前。交代可能的资源节省、额外采样计算、可逆消息保留的标签信息和不当外推风险。人类作者核对数据及模型使用权、参与者、隐私、利益冲突和署名。 | [CFP · Impact statements](https://icml.cc/Conferences/2027/CallForPapers) · [Research ethics](https://icml.cc/Conferences/2027/ResearchEthics) |
| AI 使用 | 每篇稿件都须有 AI Disclosure Statement。采用模板的参考文献前位置。按实际使用交代选题讨论、文献检索、命题与推导、实验代码、排错、统计复核、初稿写作及每类输出如何检查。人工验证完成情况由作者核实。作为实验对象的生成模型在方法中另述采样、提示、判分和验证细节。 | [作者 AI 政策 · Required AI Disclosure Statement / Methodology](https://icml.cc/Conferences/2027/UseOfGenerativeAIByAuthors) |
| 复现性 | 官方鼓励提交匿名代码。写清行为端与学习端、随机流和计费边界、题组划分、重复和重抽单位、软硬件及所有对照。恢复说明指向匿名的相对路径。 | [作者指南](https://icml.cc/Conferences/2027/AuthorInstructions) · [审稿指南 · Presentation](https://icml.cc/Conferences/2027/ReviewerInstructions) |
| 评审定位 | Theory 以证明或数学分析为主要贡献，实验可用于澄清假设和检验预测。按 soundness、presentation、significance、originality 审视主张。把标准条件化工具与本研究的具体统计实验分清。 | [贡献类型 · Theory](https://icml.cc/Conferences/2027/ContributionTypes) · [评审表](https://icml.cc/Conferences/2027/ReviewerInstructions) |

已核对下载的当届模板包及 example_paper.tex。ZIP 的 SHA-256 为 `c0e73471172b87e63511fb402efa7aa705fe485942c206648d670304a63d8f31`。初投稿使用匿名模式，引用样式为 `icml2027`。

## 六篇已录用论文的写作比较

按 PMLR 会议卷和全文核验。以下页码为论文 PDF 页序，包含附录的总页数只描述所读版本。比较的是写法，表中的评测设计各自服务于原文问题。

| 论文与卷 | 篇幅与论证顺序 | 图表、基线与变化量 | 借鉴 |
|---|---|---|---|
| [Li et al., The Optimal Token Baseline, ICML 2026](https://proceedings.mlr.press/v306/li26hy.html) | 23 页。pp.1–4 从梯度波动走到逐 token 能量和代理，再给出估计式。 | Fig.1、5–6 解释动机与代理。p.6 Table 1 含 GRPO、RLOO、OPO、OGB，pp.7–8 比较组大小与代理。 | 首段说明梯度对象，逐一标记参数空间和代理的差别。 |
| [Wang et al., Why Tree-Style Branching Matters for Thought Advantage Estimation in GRPO, ICML 2026](https://proceedings.mlr.press/v306/wang26ci.html) | 37 页。pp.3–4 先写共享上下文及方差假设，再具体化为分支。 | p.5 Fig.1，p.7 Table 2 同列回答配置与时间，p.9 Fig.2 消融分支配置。 | 同一张表披露通信、抽样和额外本地运算。 |
| [Labbi et al., Refined Analysis of Entropy-Regularized Actor-Critic, ICML 2026](https://proceedings.mlr.press/v306/labbi26a.html) | 39 页。p.3 先对齐保证，pp.4–7 从精确 critic 扩展至一般情形。 | Table 1 比较假设与保证。p.8 Fig.1 以精确 critic 作参照，改变更新频率 H。 | 固定理想统计实验，再交代数值近似的证据范围。 |
| [Monzio Compagnoni et al., On the Interaction of Batch Noise, Adaptivity, and Compression, ICML 2026](https://proceedings.mlr.press/v306/monzio-compagnoni26a.html) | 38 页。pp.2–5 列出现有条件并展示失效点，pp.6–8 解释修正。 | Table 1、2 比较算法假设与学习率约束。Fig.1 在噪声模型中核查稳定性，§4.1–4.2 对比两类近似。 | 用可算的反例指明失效条件，再给出修复条件。 |
| [Dalal et al., Policy Gradient with Tree Expansion, ICML 2025](https://proceedings.mlr.press/v267/dalal25a.html) | 27 页。pp.2–5 定义两种策略并给出方差界，pp.6–8 逐步扩展到任务。 | p.6 Fig.1 比较理论界和不同转移结构的实测方差，p.8 Fig.3 并列 PPO、奖励、方差和工人数。 | 理论分量、固定轨迹误差和任务奖励分别标明估计对象。 |
| [Li, Dwivedi & Mackey, Debiased Distribution Compression, ICML 2024](https://proceedings.mlr.press/v235/li24r.html) | 57 页。p.2 以资源、条件与误差比较组织贡献，pp.7–9 回到实例。 | Table 1 比较所需规模与保证。Fig.1–2 以 burn-in oracle 等作参照，改变子集大小与偏差来源。 | 说明指定的信息与恢复目标，给出资源合同内外的参照。 |

## 本稿建议与待核实项

作者在 D03-A 与 D04-A 确认以固定轨迹上 MC 噪声的可消除部分开篇。0.2 采用文字、公式和表格，正文 7 页。主文依次给出信息约束、风险下界、23/24 改善保证、94/95/96/97 位各自对应的恢复目标、双包反例及同消息长度与高带宽对照。双包完整证明放入附录 B。[现行蓝图](blueprint.md)

作者名单、机构冲突、实际人工验证和 OpenReview 表单待作者核实。投稿前重查当届在线政策和样式包。归档中的平台任务地址、主机与用户路径、Git 远端、访问凭据和协作批注仅留内部。
