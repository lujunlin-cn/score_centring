# Pan 等的 ABC 与跨 token 控制变量

Hsiao-Ru Pan、Florent Draye、Bernhard Schölkopf，*ABC: Advantage-Based Control Variates for Reinforcement Learning with Verifiable Rewards*，2026-09-28。TASK-010 · 2026-12-16 · 证据级别 **full_text**。已核对 arXiv 提交记录、PDF 首页及 SHA-256，页码按原文。[arXiv 2609.36058v1，23 页](../references/papers/pan_2026_abc.pdf) · [来源清单](../references/paper_sources.json)

**定理 2 优化的是单个梯度贡献。** 第 17 页附录 B 式 (27) 后的备注明确指出，按轨迹求和会引入跨时间协方差。这个限制直接对应提案 §2.5。作者在第 6 页还明确说明 ABC 与 TrajCV 的优势、价值重参数化关系。

## 原文结果与条件

- 第 2–4 页 §2、式 (1)–(7)。理论以同策略折扣 MDP 为背景，语言模型应用取有限时域、不折扣，状态含提示和已生成前缀。要求 $\sum_a\pi(a\mid s)\widehat A(s,a)=0$。引理 1 令异时刻优势与分数的乘积期望为零。附录 B 第 15 页分别按先后顺序条件化证明这一点。
- 第 5 页定理 2 式 (8)–(10)，附录 B 第 16–17 页式 (18)–(27)。记 $s^\pi_0$ 为当前动作分数，单项更新为
  $$
  \bigg(G-\widehat V(s_0)-\sum_{u\ge0}\gamma^u\widehat A(s_u,a_u)\bigg)s^\pi_0
  +\sum_a\widehat A(s_0,a)\nabla_\theta\pi_\theta(a\mid s_0).
  $$
  当前动作的解析补偿恢复 $E[G s^\pi_0]$。真 $(A^\pi,V^\pi)$ 在此类中使协方差矩阵按半正定序最小，任意合规近似多出 $E[DD^\top]$，$D$ 见式 (9)。证明用到环境残差给定状态和动作后均值为零。算法 1 第 8 页才把逐步贡献求和。
- 第 6 页 §3.2 推论 3，附录 B 第 17–18 页式 (28)–(36)。确定性环境下真值令残差消失，剩下当前状态的条件期望。若回报预测误差逐条小于 $\epsilon$，超额协方差以 $\epsilon^2$ 乘当前步 Fisher 矩阵为上界。平均训练损失小不足以保证逐条误差界。第 21–23 页附录 C.4 式 (37)–(39) 给出优势中心与解析补偿实现。
- 第 15 页附录 A 式 (11)–(17) 的二臂例子取 $R=a$、$\pi(1)=p$。使用真价值基线后方差为 $p(1-p)(1-2p)^2$，当 $2/3<p<1$ 时超过原方差 $p(1-p)^3$。这是单步价值基线的反例。

## 对项目的独立推导

**与 Zhao 的精确对应。** 固定题目，有限时域，$\gamma=1$，确定性终端奖励 $R$，令 $Q_j=E_q[R\mid h_j,y_j]$，$V_j=E_q[R\mid h_j]$，$A_j=Q_j-V_j$，$x_j$ 为 $q$ 下中心分数。把解析补偿写为 $c_j=E_q[A_jx_j\mid h_j]$，按 $q$ 中心化优势，逐项保持 $E_q[Rx_j]$。同策略时原文公式直接适用，失配时这一改写对应 T2。由 $R-Q_i=\sum_{j>i}A_j$ 得

$$
\hat g_Q-\hat g_{\rm ABC}
=\sum_i(R-Q_i)x_i=\sum_j A_j\sum_{i<j}x_i,
\qquad \hat g_{\rm ABC}=\sum_i c_i.
$$

右侧正好是 Zhao 附录 A.3 式 (19) 各步的第一部分。剩余波动来自未来梯度贡献的条件期望差。若用 $\pi_\theta$ 中心优势、在 $q$ 下采样，或仍用 $\nabla\pi_\theta$ 做原样补偿，需另证相应条件矩。[Zhao 卡](zhao_2026_variance_optimal.md) · [提案 §2.1、§2.5、§5](../research_proposal.md)

**用 P5a 检查最优性范围。** 两个独立均匀符号 $a,b$ 兼作分数，$R=\mathbf1\{a\ne b\}$。真值 ABC 的第一项为零，第二项为 $E[Rb\mid a]=-a/2$，总方差 $1/4$。原始 $R(a+b)$ 处处为零。该例满足定理 2 的逐项结论，同时显示逐项改进可破坏整条轨迹的抵消。[EXP-001 P5a](../experiments/EXP-001/spec.md)

**有限组边界。** 第 3 页式 (3) 的组均值含本条，等于把均匀留一残差乘 $(K-1)/K$。ABC 算法本身使用 critic 和同一轨迹的未来优势。全文未见通过同题 $K-2$ 条共同同伴分析能量加权留一的条件平方范数，也未见固定 $\mathcal L(R,\|S\|^2)$ 与 $E[RS]$ 的风险识别判据。[有限组命题 §1–4](../experiments/EXP-002/v1.1/review/identification.md)

## 实验证据及未核实项

第 6–10 页 §4、图 4、表 1 及第 18–22 页附录 C。作者用约 820 万条离线轨迹训练 8B critic，0.6B、1.7B、4B actor 各在线更新 100 步，每步 8,192 条。首步用 4,096 条轨迹估计协方差迹，1.7B 上加入优势未进一步降方差。第 7 页声明 actor 同策略，第 20–21 页的失配修正属于 Dr. GRPO 对照。第 11–12 页列出 critic 成本和迁移限制。未独立复核实现、训练结果或等墙钟比较。
