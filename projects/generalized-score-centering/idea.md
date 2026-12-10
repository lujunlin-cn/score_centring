# Research Idea V1.2 — Generalized Score Centering under Training–Inference Mismatch

**状态**：GPT 独立审查完成的修订稿（供 Human 决策；EXP-001 等待批准）
**版本**：V1.2（GPT 独立审查修正版）——按 Human 本轮审查意见修正了定理假设、聚合约束、分解引理、二分定理、二阶矩/方差区分、T3 权重分类与六轴表述；新增乘性/仿射刚性（推论 M）、加法控制变量图景（§5.6）与数学预实验协议（`experiments/EXP-001/spec.md`）。历史修订记录见 §11，GPT 独立审查记录见 §12；V1.0/V1.1 的相应表述一律以本版为准。
**范围**：四个指定切入点；不包含实验与训练代码；最终研究方向未定。

---

## 0. 阅读范围、方法与标记

### 0.1 证据来源

本文件基于两类材料：

1. **仓库内 14 篇 PDF 的原文精读**（编号沿用 `paper/` 目录）：
   01 OTB（2602.07078）、02 Curse of Horizon（1910.06508）、03 Greensmith Baselines（NeurIPS 2001）、
   04 Score Centering（2609.20807）、05 Regularized SC（2611.21791）、06 Baselines and SC（2610.22263）、
   07 Trust Region Masking（2512.23075）、08 Sequence-Level SC（2612.02448）、09 TrajCV（1908.03263）、
   10 Active IS（RLJ 2024）、11 Action-Dependent Baselines（1803.07246）、12 Marginalized IS（NeurIPS 2019）、
   13 Variance-Reduced PG（NeurIPS 2021）、14 Estimated Behavior Policy IS（2021）。
2. **补充检索得到的近期工作**，按证据等级标注：
   - `2610.04766`（Variance-Optimal Control Variates for Learning with Black-box Feedback, Zhao et al.）：已读摘要、引言、问题设定与 §4.1（原文部分）；
   - `2610.40945`（DLC, On the Origin and Evolution of Training-Inference Mismatch）、`2612.02058`（GRACE, Refresh or Reweight）：TIM 校正，目前仅读摘要，**不用于 novelty 判断**，仅用于风险提示；
   - `2609.36058`（ABC, Advantage-Based Control Variates for RLVR）：轨迹级控制变量（非 TIM），仅读摘要，用于奖励侧 CV 的撞车风险提示。

> 规则：凡"仅摘要"的工作，本文件不据此断言其定理内容；涉及新颖性边界的判断只使用已读原文的部分。

### 0.2 标记约定

| 标记 | 含义 |
|---|---|
| 【已有】 | 已在文献中明确成立，附原文位置 |
| 【推导】 | 本文件的数学推导（命题编号），尚未经独立审稿 |
| 【假设】 | 研究假设，尚无可证证据 |
| 【反例】 | 本文件构造的反例（明确标注构造方式） |

### 0.3 一句话结论（先给出，后文展开）

对四个方向的审计得到一个统一的图景：

> **在"逐 token、奖励无关、保持协方差估计量"的类里，Score Centering 是唯一的（刚性定理）。**
> **文献中真正有效的推广都不在这个类里：它们要么让变换依赖奖励（baseline / tilted centering），要么改变测度（IS / TIS / 序列权重），要么跨 token 耦合（完整梯度方差），要么引入估计误差（top-k / MC centering）。**
> **因此，"扩大 Score Estimator 的函数空间"这一提法需要被精确化：函数空间的大部分看似自由的方向是幻觉；真实的自由度只有六个轴（0–5），其中跨 token 轴的真实内容是加法零均值控制变量（聚合层面的逐 token 重分配只是规范冗余），它在 TIM + SC 的设定下仍未被系统研究。**

---

## 1. 统一设定与三个必须区分的目标

### 1.1 设定

- Prompt $x\sim d$，回复 $y=(y_1,\dots,y_T)$，前缀 $h_t=(x,y_{<t})$，动作 $a=y_t\in\mathcal V$（$|\mathcal V|=V$）。
- 训练器策略 $p_\theta(a\mid h_t)$，采样器（推理引擎）$q(a\mid h_t)$。TIM 指 $q\neq p_\theta$（量化、staleness、引擎数值差异、MoE 路由等）。
- 分数 $s_t(a)=\nabla_\theta\log p_\theta(a\mid h_t)\in\mathbb R^d$；采样器期望分数
  $$\bar s_t(h_t)=\mathbb E_{q(\cdot\mid h_t)}[s_t]=\sum_{v\in\mathcal V}q(v\mid h_t)\,s_t(v).$$
- 奖励 $R(y)$（序列级，可含 per-token 项），优势 $A$。除特别说明外，$R$ 有界。
- 记 $\mathbb E_q$ 为对 $y\sim q$ 的期望；$\mathrm{Cov}_q(R,s_t\mid h_t)$ 为给定前缀、对当前 token 与后续随机性的条件协方差。

### 1.2 三个目标（文献中经常被混用）

**T1（真实策略梯度）**
$$\nabla J_p(\theta)=\mathbb E_{y\sim p_\theta}\Big[R(y)\sum_{t=1}^T s_t(y_t)\Big].$$
这是 SGD 在理论上应该跟随的量。

**T2（协方差估计量，SC 的实际目标）**
$$\mathcal C_q(R):=\sum_{t=1}^T\mathbb E_q\big[\mathrm{Cov}_q(R,s_t\mid h_t)\big].$$
由 04 的条件协方差恒等式【已有，04 Eq. (3)–(5)】：
$$\mathbb E_q[R\,s_t\mid h_t]=\mathbb E_q[R\mid h_t]\,\bar s_t+\mathrm{Cov}_q(R,s_t\mid h_t),$$
且对任意前缀可测中心化 $c_t(h_t)$，
$$\mathbb E_q[R\,(s_t-\bar s_t)\mid h_t]=\mathrm{Cov}_q(R,s_t\mid h_t).$$
因此 SC 估计量 $\hat g_{\mathrm{SC}}=\sum_t R(s_t-\bar s_t)$ 是 $\mathcal C_q(R)$ 的无偏估计。

**T3（加权/倾斜估计量）**
权重必须分三类，混用会算错对象：
1. **条件权重** $w_t(h_t)\ge0$（前缀可测）：目标为 $\sum_t\mathbb E_q[w_t\,\mathrm{Cov}_q(R,s_t\mid h_t)]$，即按前缀重加权的 T2；
2. **Token 比率** $g_t=p_\theta(y_t\mid h_t)/q(y_t\mid h_t)$：只校正当前 token 的测度；
3. **前缀/全轨迹比率** $\rho_t=\prod_{i\le t}g_i$、$\rho=\rho_T$：IS/TIS 家族（02 的 horizon 指数方差）。

精确 IS（$w=\rho$）**不一定**回到 T1：它回到"T1 减去一个采样器漂移项"，只有当中心化用 $\bar s^p_t$ 而非 $\bar s^q_t$ 时才精确等于 T1 的协方差部分。V1.1 给出统一的混合测度公式（§1.5）【推导；与 04 §A.2、08 Prop. 2(g) 的逐式对照列入 GPT 复核清单】。

### 1.3 关键事实：SC 不是 T1 的无偏估计

【已有，04 的明确表述】SC 的期望更新等于"on-policy 更新，但协方差在采样分布 $q$ 下测量"：

$$\mathbb E_q[\hat g_{\mathrm{SC}}]=\mathcal C_q(R),\qquad \nabla J_p=\mathcal C_p(R).$$

两者之差 $\mathcal C_q(R)-\mathcal C_p(R)$ 是**协方差测度失配**，SC 不修正它；精确 IS 或带 critic 的基线才修正它。
这一事实是本轮审计的基点：**"消除漂移"只保证估计量等于 T2，不保证等于 T1。** 所有"一般化 SC"的方案都必须先声明自己瞄准哪个目标，否则"最优"无从定义。

### 1.4 已有结果的边界（盘点）

| 结果 | 原文位置 | 内容 |
|---|---|---|
| 漂移分解 | 04 Eq. (3) | $\mathbb E_q[Rs_t\mid h_t]=\mathbb E_q[R\mid h_t]\bar s_t+\mathrm{Cov}_q(R,s_t\mid h_t)$ |
| SC 的精确性 | 04 Eq. (4)–(5) | $s_t-\bar s_t$ 条件零均值，期望更新 $=\mathrm{Cov}_q$ |
| SC 与 IS 复合 | 04 §A.2 | 精确 IS 下的中心化修正；截断 IS 破坏精确性（V1.1 的精确形式见 §1.5，须与 04 逐式核对） |
| top-k 中心化 | 04 §4.1 | 尾部用训练器分布重标定 |
| 协方差估计量 | 06 Prop. 5, 8–11, 14–15 | 样本均值/已知均值估计量等价性；token/序列级中心化与 group baseline 的关系 |
| 最优标量基线 | 03 Thm 4；06 Eq. (21) | $b^\star=\mathbb E[R\|s-\bar s\|^2]/\mathbb E[\|s-\bar s\|^2]$（形式随参数化不同） |
| 序列级精确中心化 | 08 Thm 1 | $c_t=\mathbb E_q[W_t s_t\mid h_t]$，对任意策略/采样器/失配精确 |
| 序列权重与可选停止 | 08 Prop. 2, Cor. 1 | running ratio、stop-and-mask/clip 下的精确性 |
| Token 基线 | 01 App. C | 精确 $B_t^\star$ 含跨 token 项（Eq. 29–30），再以 Gradient Consistency / 因果近似化简（Eq. 31–34, Assumption C.2） |
| 控制变量最优性 | 2610.04766 §4.1, Thm 4.4/4.5 | 共享参数下逐动作最优 $\neq$ 整体最优；闭式投影修正 |
| 轨迹级 CV | 09 | per-state baseline 留下跨时间耦合项 |
| RSC 与收敛 | 05 Thm C.1/C.2 | KL 正则 + MC centering 的 $O(H\log(N/\epsilon))$ 轮界 |
| TIM 分解与修正 | 2610.40945、2612.02058（摘要级） | discrepancy/lag 分解；bias floor 与 leak |

**盘点结论（暂定）**：逐 Token SC、加权/序列级 SC、reward-side baseline 与 CV 最优性已有强结果。基于目前完整阅读的文献，尚未找到与本文定理 R 完全相同的“奖励无关逐 Token 变换 + 对所有有界奖励保持条件协方差”的可行集刻画；但 06、08 及未完成全文审查的 TIM 工作是近邻。该判断不是 novelty 结论，必须待补充全文审查后确认。

### 1.5 T3 的精确化：混合测度公式（V1.2 修正）

**引理 T3（非负权重的混合测度公式；【推导】）**
设 $W\ge0$，$0<Z:=\mathbb E_q[W]<\infty$，并定义概率测度 $H$：
$$\frac{dH}{dQ}=\frac{W}{Z}.$$
记 $\bar s_t^H=\mathbb E_H[s_t\mid h_t]$。则
$$
\boxed{\mathbb E_q[W R(s_t-\bar s_t^q)]
=Z\,\mathbb E_H[\operatorname{Cov}_H(R,s_t\mid h_t)
+\mathbb E_H[R\mid h_t](\bar s_t^H-\bar s_t^q)] .}
$$
证明：先用 $\mathbb E_q[Wf]=Z\mathbb E_H[f]$，再对 $H$ 使用条件协方差分解。$\square$

若 $Z=1$，公式退化为概率密度比形式。若权重经过截断，通常 $Z\ne1$；此时必须保留归一化因子 $Z$。不能把未归一化的 clipped weight 直接称为概率测度密度比。

**权重实例**（以下假设权重非负且相关期望存在）：

| 权重 $W$ | 归一化后的 $H$ | $\bar s_t^H$ | 说明 |
|---|---|---|---|
| $1$ | $Q$ | $\bar s_t^q$ | 原始 T2 |
| $w(h_t)$ | 仅重加权 Prefix 分布 | $\bar s_t^q$ | $Z E_H[\operatorname{Cov}_q] = E_q[w\operatorname{Cov}_q]$ |
| $g_t=p(y_t\mid h_t)/q(y_t\mid h_t)$ | 当前 Token 用 $p$，其他位置用 $q$ | $\bar s_t^p=0$ | 单 Token 混合测度 |
| $\rho_{t-1}=\prod_{i<t}g_i$ | 前缀 $<t$ 用 $p$，当前及未来用 $q$ | $\bar s_t^q$ | 前缀重加权，不改变当前动作条件分布 |
| $\rho_t=\prod_{i\le t}g_i$ | 前缀 $\le t$ 用 $p$，未来用 $q$ | $\bar s_t^p=0$ | 前缀 IS 的混合测度 |
| $\rho_T=\prod_{i\le T}g_i$ | 全轨迹用 $p$ | $\bar s_t^p=0$ | 完整 IS |
| $\widetilde g_t=\operatorname{clip}(g_t,l,u)$ | 当前 Token 按 $q\widetilde g_t$ 重加权，其他位置按 $q$ | $E_q[\widetilde g_t s_t\mid h_t]/E_q[\widetilde g_t\mid h_t]$ | 对应 token-level TIS；条件归一化常数通常依赖 $h_t$，不等于原始 $p$ 条件分布 |
| $\widetilde\rho_t=\operatorname{clip}(\rho_t,l,u)$ | $dH\propto\widetilde\rho_t dQ$ | 由归一化后的 $H$ 决定 | prefix/sequence ratio clipping；$Z=E_q[\widetilde\rho_t]$ 通常不等于 1 |

**完整 IS 的两个精确结论**（假设 $P\ll Q$）：

(i) 使用采样器中心 $\bar s_t^q$：
$$
\mathbb E_q\left[\rho_T R\sum_t(s_t-\bar s_t^q)\right]
=\nabla J_p-\sum_t\mathbb E_p[\mathbb E_p(R\mid h_t)\bar s_t^q].
$$
(ii) 使用训练器中心 $\bar s_t^p=0$：
$$
\mathbb E_q\left[\rho_T R\sum_t(s_t-\bar s_t^p)\right]
=\sum_t\mathbb E_p[\operatorname{Cov}_p(R,s_t\mid h_t)]
=\nabla J_p.
$$
第二个等式使用 $\mathbb E_p[s_t\mid h_t]=0$。因此，完整 IS 下使用哪个条件中心具有精确的估计目标差异。

**边界**：TIS/clipping 权重不是原始 RN 导数。若使用 clipped weight，必须通过上面的 $Z,H$ 公式重新写出 estimand；不能直接沿用完整 IS 的无偏结论。
---

## 2. 方向一：加性中心化项的唯一性——数学边界

### 2.1 已知命题及其真实强度

设前缀 $h$ 固定，$q(\cdot\mid h)$ 在 $\mathcal V$ 上满支撑。

**命题 1（前缀型唯一性；【已有】的精确表述）**
设 $c(h)\in\mathbb R^d$ 只依赖前缀。则
$$\mathbb E_q[s_t-c(h)\mid h]=0\iff c(h)=\bar s_t(h).$$
证明：条件期望的定义。$\square$

这个命题是真的，但它是条件期望的定义式，**信息量全部在前提里**：它默认了 (i) 中心化项只依赖前缀；(ii) 要求的是"逐前缀、逐 token 的条件零均值"。
一旦允许 $c$ 依赖动作，唯一性立刻消失：条件 $\mathbb E_q[s_t-c(h,y_t)\mid h]=0$ 只是每个前缀上的**一个向量方程**，而 $c(h,\cdot)$ 有 $V$ 个自由度。

### 2.2 两个不同强度的公理

把"漂移消除"写成两个可分离的公理。记 token 级乘子 $T(h,y_t)\in\mathbb R^d$，估计量贡献为 $R\cdot T(h,y_t)$。

- **DF1（常量奖励零更新）**：对任意常数 $c$，$\mathbb E_q[c\,T\mid h]=0$，即 $\mathbb E_q[T\mid h]=0$。
  含义：奖励不含任何 token 信息时，更新必须为零。这是 SC 文献实际使用的公理（04：常量奖励下应无学习）。
- **DF2（协方差估计量保持）**：对任意有界奖励 $R$，
  $$\mathbb E_q[R\,T\mid h]=\mathrm{Cov}_q(R,s_t\mid h).$$
  含义：估计量逐前缀地等于 T2。

显然 DF2 $\Rightarrow$ DF1（取 $R\equiv c$）。反过来不成立。

**命题 2（DF1 很弱；【推导】）**
DF1 等价于 $T(h,\cdot)$ 在 $q(\cdot\mid h)$ 下零均值。其可行集是每个前缀上的 $(V-1)d$ 维线性空间，**不唯一确定任何东西**；命题 1 的唯一性来自"$T$ 不依赖动作"这一额外限制，而不是 DF1 本身。

### 2.3 刚性定理：DF2 的唯一解

**定理 R（刚性定理；【推导】；V1.1 补全假设）**

*假设*：
(A1) 固定 $\theta$、有限动作集 $V$、固定前缀 $h$；$q(\cdot\mid h)$ 满支撑（$q(v\mid h)>0$）；$p_\theta(\cdot\mid h)$ 为有限 logits 的 softmax（自动满支撑；硬 top-k 掩码使分数无定义，属边界）。
(A2) $T(h,\cdot):\mathcal V\to\mathbb R^d$ Borel 可测、$q$-可积，且**不依赖奖励 $R$**（reward-agnostic）——这是类定义，不是技术假设。
(A3) 对 $q$-a.e. $h$，DF2 对**所有有界可测 $R=R(\omega)$ 成立**（同一个 $T$ 同时满足；不要求 $T$ 逐 token，也不要求 $T$ 只看 $h_t$）。
*结论*：$T(h,v)=s_t(h,v)-\bar s_t(h)$ 对 $q$-a.e. $h$ 与所有 $v$ 成立。

证明（一般有界试验函数版）：令 $D(h,v)=T(h,v)-s_t(h,v)+\bar s_t(h)$。DF2 与协方差恒等式相减，得到 $\mathbb E_q[R D\mid h]=0$，对所有有界标量可测函数 $R$ 成立。对每个坐标 $j$，取 $R= D_j(h,y_t)\mathbf 1\{\|D(h,y_t)\|\le M\}$，得到
$$\mathbb E_q[D_j^2\mathbf 1\{\|D\|\le M\}\mid h]=0.$$
令 $M\to\infty$，得 $D_j=0$，对所有坐标成立。这里的 $R$ 必须是允许的奖励测试函数；若奖励类不允许依当前动作变化，证明不成立。$\square$

证明（单点动作基版，需满支撑）：若奖励类包含 $R=\mathbf 1\{y_t=v\}$，则 $q(v\mid h)D(h,v)=0$。由 $q(v\mid h)>0$ 得 $D(h,v)=0$。若 $q$ 不满支撑，结论仅对 $q$-几乎处处动作成立。$\square$

**假设的适用范围**：(A3) 中"对所有有界 $R$"是公理强度所在——它正是 SC 文献的实际主张（04：对任意奖励成立）。若把它削弱为单个 $R$ 或某个子类，刚性立即退化（见下文边界与命题 4(d)）。

**这个定理的含义**比命题 1 强得多：
1. 它不假设 $T$ 线性、不假设 $T$ 是"减法"、不假设 $T$ 形如 $s-c$；任何可测变换都被钉死。
2. 它把"唯一性"从"前缀型加性中心化"推广到了**全部逐 token 的奖励无关变换**。
3. 它的证明只有两行——这既是优点（稳健），也是弱点（审稿人可能认为平凡）。其价值在陈述与推论，而不在证明技术。

**定理 R 的边界（V1.1 修正）**：
- **奖励无动作信号 $\Rightarrow$ DF2 退化为 DF1**：若奖励类中所有 $R$ 在给定 $h$ 下与 $y_t$ 条件独立（$u_v\equiv u_0$），则 DF2 只剩 $\sum_v q_vT_v=0$，可行集是 $(V-1)d$ 维——刚性完全消失。刚性的驱动力是"奖励类能在各动作上独立变化"。
- **聚合约束**：若只要求 $\sum_t$ 层面对所有有界 $R$ 成立，则总和被唯一钉死（命题 4b），token 间"补偿"是逐点为零的规范冗余，**不产生统计自由度**；真正的跨 token 自由度来自加法零均值控制变量（§5.6）。
- **奖励相关 $T$**：$T$ 依赖 $R$ 时定理不适用——这是奖励侧（baseline/tilt）的自由度。
- **加权测度**：DF2 换成 $q_w$ 后刚性针对 $q_w$；估计量目标随之改变（§1.5）。
- **分数误设**：$s\neq\nabla\log p$（温度错、top-k 截断）时，刚性的对象是误设分数的协方差——边界，也可能是扩展点。
- **$q$ 的满支撑**：只在坐标变分版（奖励类限于 $u(y_t)$）中需要；一般版不需要。

### 2.4 放松 DF2：分数线性部分与 p-方向项

若把 DF2 放松为 DF1，可行集是什么形状？对 softmax 策略有一个干净的分解，但必须小心：**softmax 分数永远线性相关**，因为
$$\sum_{v\in\mathcal V}p_\theta(v\mid h)\,s_t(h,v)=\nabla_\theta\sum_v p_\theta(v\mid h)=\nabla_\theta 1=0.$$
所以 $\operatorname{rank}\{s_t(h,v)\}\le V-1$，且 $p$ 总在关系空间中；$r=V-1$ 当且仅当关系空间恰为 $\mathrm{span}\{p_\theta(\cdot\mid h)\}$（无额外线性关系）。

**引理 L（分解引理；【推导】；V1.1 修正）**
记 $S=(s_1,\dots,s_V)^\top\in\mathbb R^{V\times d}$，$r=\operatorname{rank}S$，$K=\{T\in\mathbb R^{V\times d}:\sum_vp_vT_v=0\}$，$\mathcal B=\{Bs:B\in\mathbb R^{d\times d}\}$。
(i) 恒有 $\mathcal B\subseteq K$，$\dim K=d(V-1)$，$\dim\mathcal B=dr$。故 $\mathcal B=K$ **当且仅当 $r=V-1$**。
(ii) 若 $r=V-1$：每个 $T$ 有唯一分解 $T=Bs+\lambda p$，其中 $\lambda=\sum_vp_vT_v/(p\cdot p)$ 唯一，$Bs$ 作为分量唯一；$B$ 作为**矩阵**唯一当且仅当 $r=d$，一般地 $B$ 的核为 $K_0=\{K:Ks_v=0\ \forall v\}$，$\dim K_0=d(d-r)$。
(iii) 若 $r<V-1$：$\mathcal B\subsetneq K$，存在不能写成 $Bs+\lambda p$ 的 $T$。
(iv) DF1 在分解下等价于 $B\bar s_t+(p\cdot q)\lambda=0$。SC 对应 $\lambda_{\mathrm{SC}}=-\bar s_t/(p\cdot p)$，且 $B_{\mathrm{SC}}s_v=s_v-\bar s_t+\bar s_t\,p_v/(p\cdot p)$。

证明：(i) $\sum_vp_v(Bs)_v=B\sum_vp_vs_v=0$；$\dim K=dV-d$；$\dim\mathcal B=dr$（$B\mapsto Bs$ 的核为 $K_0$，$\dim K_0=d(d-r)$）。(ii) 直和性：若 $\lambda p=Bs$，则 $\lambda(p\cdot p)=\sum_vp_v(Bs)_v=B\sum_vp_vs_v=0$，故 $\lambda=0$；存在性由 $\lambda=\sum_vp_vT_v/(p\cdot p)$ 与 $T-\lambda p\in K=\mathcal B$ 得到。(iv) 直接计算。$\square$

**含义（V1.1 修正）**：
1. 分解是**规范坐标**，但只在秩条件 $r=V-1$ 下覆盖全空间；此时唯一的是**分量** $(Bs,\lambda)$，$B$ 作为矩阵不唯一（核 $K_0=\{K:Ks_v=0\}$）。"参数唯一"与"分量唯一"必须区分。
2. "不存在独立的非线性动作依赖类别"这一说法只在 $r=V-1$ 时成立；$r<V-1$ 时 $\{Bs\}$ 是 $K=\{\sum_vp_vT_v=0\}$ 的真子空间，存在无法写成 $Bs+\lambda p$ 的变换。**秩条件是被检验的前提，不是自动成立的事实。**
3. DF1 只给出 $d$ 个约束 $B\bar s+(p\cdot q)\lambda=0$；决定估计量的是 $\mathbb E_q[R(Bs+\lambda p)\mid h]$。$B$ 的核冗余（$\dim K_0=d(d-r)$）不进入估计量。
4. SC 的 $\lambda_{\mathrm{SC}}=-\bar s/(p\cdot p)$，且 $B_{\mathrm{SC}}s_v=s_v-\bar s+\bar s\,p_v/(p\cdot p)$——$B_{\mathrm{SC}}=I$ 当且仅当 $\bar s=0$。"SC 是纯 $Bs$"的说法不精确。

**秩条件与两类反例（V1.1 新增）**：
- $r=V-1$ 需要 $V-1\le d$ 且除 $p$ 外无额外线性关系。全参数微调时 $d=|\theta|\gg V$，一般成立；把 $\theta$ 限制为最后一层 logits 时 $d=V$，$r=V-1=d-1$，分解存在但 $B$ 不唯一（$\dim K_0=d$）；$d<V-1$ 时分解失效。
- 降秩反例（$V=3,d=1$）：$p=(1/2,1/4,1/4)$，$s=(1,-2,0)$，$T=(0,1,-1)$：$\sum_vp_vT_v=0$，但 $T\notin\{Bs\}=\mathrm{span}\{(1,-2,0)\}$。
- 核反例（$B$ 不唯一）：任取 $K\neq0$ 使 $Ks_v=0$ 对所有 $v$（$d>r$ 时可构造），则 $B$ 与 $B+K$ 给出同一变换、同一估计量。

**推论 M（乘性/仿射中心化的刚性；【推导】；V1.1 新增）**
设 $T(h,v)=M(h)s_t(h,v)-c(h)$（$M\in\mathbb R^{d\times d}$，$c\in\mathbb R^d$）满足 DF2 对所有有界 $R$。则
$$M|_{\operatorname{span}\{s_v\}}=I,\qquad c=M\bar s_t=\bar s_t,$$
且当 $r=d$ 时 $M=I$ 唯一；$M$ 在 $\operatorname{span}\{s_v\}^\perp$ 上的作用不进入估计量（规范冗余）。
证明：$R\equiv1$ 给 $M\bar s=c$。一般 $R$：$M\mathbb E_q[Rs]-c\mathbb E_q[R]=\mathbb E_q[Rs]-\bar s\,\mathbb E_q[R]$；代入 $c=M\bar s$ 得 $(M-I)\mathrm{Cov}_q(R,s)=0$ 对所有 $R$，而 $\{\mathrm{Cov}_q(R,s\mid h)\}$ 张成 $\operatorname{span}\{s_v-\bar s\}=\operatorname{span}\{s_v\}$。$\square$
含义：逐动作缩放、逐元素缩放 $m\odot s$、仿射 $Ms-c$ 都**不是**新的保持类——DF2 把它们钉死为 $M=I$、$c=\bar s$。允许 $M\neq I$ 时，估计量变为 $M\,\mathrm{Cov}_q(R,s\mid h)$，即估计量的线性变换（预条件），属于目标轴。分数归一化 $s/\|s\|$ 等非线性乘性变换由定理 R（$T_v$ 任意）直接覆盖，同样塌缩。
边界：与定理 R 相同——若奖励类缺少 $R\equiv1$（例如只看非负奖励的缩放类）或缺少足够变化的 $R$，$M$ 不可识别；这是"公理选择"边界，不是技术细节。

**推论（松弛后的估计量映射；【推导】）**
在引理 L 的分解下，DF1 类中估计量的条件期望为
$$\mathbb E_q[R\,T\mid h]=B\big(\mathbb E_q[R\mid h]\bar s_t+\mathrm{Cov}_q(R,s_t\mid h)\big)+\lambda\,\mathbb E_q[R\,p_\theta(y_t\mid h)\mid h],\qquad \lambda=-\frac{B\bar s_t}{p_\theta\cdot q}.$$
即：放松 DF2 到 DF1，得到的是一族**按 $(B,\lambda)$ 参数化、由 $d$ 个约束联系起来的协方差型估计量**；它们一般改变估计量本身。定理 R 已经说明：只有 $T=s-\bar s$ 对所有 $R$ 保持 T2；分解式进一步说明，其余选择的偏差有显式结构（$B$ 作用在"均值项 + 协方差项"上，$p$-项按奖励与训练器概率的协方差进入）。

### 2.5 放松"奖励无关"：tilted centering 与"二阶矩 vs 方差"的精确区分

若允许中心化依赖 $R$，唯一性消失。最重要的一族是 **$R^2$ 倾斜的条件均值**。必须把三个对象分开：**二阶矩最优**（$R^2$ 倾斜投影）、**无约束方差最优**（有符号权重，一般不是投影）、**保持 T2 的约束最优**（只有 $\bar s$）。

**命题 3（二阶矩最优、方差最优与约束最优；【推导】+【反例】；V1.2 修正）**
固定 $h$。假设 $E_q[R^2\mid h]>0$；方差最优公式另要求 $\operatorname{Var}_q(R\mid h)>0$。若 $R=0$ q-a.s.，二阶矩目标无信息；若 $R$ 为条件常数，方差目标对 $c$ 不敏感。在加性类 $T_c=R(s_t-c(h))$（$c$ 前缀可测）中，记 $S(c)=\mathbb E_q[R^2\|s_t-c\|^2\mid h]$，$\mathrm{Var}(c)=\mathbb E_q\|R(s_t-c)\|^2-\|\mathbb E_q[R(s_t-c)]\|^2$，$\mu=\mathbb E_q[R\mid h]$。

(a) **二阶矩最优**：$c^\star=\mathbb E_q[R^2s_t\mid h]/\mathbb E_q[R^2\mid h]=\mathbb E_{q_R}[s_t\mid h]$（$q_R\propto qR^2$），且
$$S(c)=S(c^\star)+\mathbb E_q[R^2\mid h]\,\|c-c^\star\|^2,\qquad S(\bar s_t)-S(c^\star)=\frac{\|\mathrm{Cov}_q(R^2,s_t\mid h)\|^2}{\mathbb E_q[R^2\mid h]}.$$

(b) **无约束方差最优**：
$$c_{\mathrm{var}}=\frac{\mathbb E_q[R^2s_t\mid h]-\mu\,\mathbb E_q[Rs_t\mid h]}{\mathbb E_q[R^2\mid h]-\mu^2}=\frac{\mathbb E_q[R(R-\mu)s_t\mid h]}{\mathrm{Var}_q(R\mid h)},$$
且 $\mathrm{Var}(c)=\mathrm{Var}(c_{\mathrm{var}})+\mathrm{Var}_q(R\mid h)\|c-c_{\mathrm{var}}\|^2$。$c^\star$ 一般**不是**方差最优：$c^\star=c_{\mathrm{var}}$ 当且仅当 $\mu=0$，或 $\mathbb E[R^2]\mathbb E[Rs]=\mu\mathbb E[R^2s]$（后者是低维巧合，一般 $V\ge3$ 时不成立）。$c_{\mathrm{var}}$ 的权重 $R(R-\mu)$ 有符号，**没有**概率测度解释。

(c) **保持 T2 的约束最优**：$\mathbb E_q[R(s_t-c)\mid h]=\mathrm{Cov}_q(R,s_t\mid h)+\mu\,(\bar s_t-c)$；当 $\mu\neq0$ 时，保持 T2 的**唯一**解是 $c=\bar s_t$；当 $\mu=0$ 时 $c$ 任意（估计量对 $c$ 不敏感）。

(d) **偏差公式**：$\mathbb E_q[R(s_t-c^\star)\mid h]-\mathrm{Cov}_q(R,s_t\mid h)=\mu\,(\bar s_t-c^\star)=-\mu\,\mathrm{Cov}_q(R^2,s_t\mid h)/\mathbb E_q[R^2\mid h]$。

**反例 1（$V=2$，估计量销毁；【反例】）**：$q$ 均匀，$s=(v,-v)$（$\bar s=0$），$R=(1,0)$。$c^\star=v$；估计量取值 $R(s-v)\in\{0,0\}$，方差 $0$，均值 $0\ne v/2=\mathrm{Cov}_q(R,s)$——**用全部信号换取零方差**。

**反例 2（$V=3$，$c^\star\ne c_{\mathrm{var}}$；【反例】，精确分数）**：$q$ 均匀，$s_1=(1,0)$，$s_2=(0,1)$，$s_3=(-1,-1)$，$R=(2,1,0)$。解析值：$\mu=1$，$\mathrm{Cov}_q(R,s)=(2/3,1/3)$，$c^\star=(4/5,1/5)$，$c_{\mathrm{var}}=(1,0)$；$S(c^\star)=8/15$，$S(c_{\mathrm{var}})=2/3$；$\mathrm{Var}(c^\star)=112/225$，$\mathrm{Var}(c_{\mathrm{var}})=4/9=100/225$，差 $=\mathrm{Var}(R)\|c^\star-c_{\mathrm{var}}\|^2=4/75$；$c^\star$ 的均值偏移 $=-(4/5,1/5)$。

**结论**：$c^\star$ 只能称为**二阶矩最优**；把它直接称作"方差最优"是错的。在保持 T2 的加性类里没有倾斜自由（$c=\bar s$）；倾斜是以估计量为代价的二阶矩/方差交换，价格由 (a)(b) 的二次恒等式精确给出。这也是"偏差约束下最小化方差"这一拓展方向的正确坐标（按用户指示，仅作为最低优先级）。

### 2.6 方向一的小结：唯一性成立，但它是"公理选择"的唯一性

| 放松 | 得到的自由度 | 是否已被覆盖 | 判定 |
|---|---|---|---|
| DF2 → DF1（逐 token，允许任意 $T_v$） | 每前缀 $(V-1)d$ 维零均值类；一般改变估计量 | 未见系统研究 | 【推导】结构事实，非新估计器 |
| 逐 token → 聚合 | 聚合样本估计量被逐点钉死；token 分解仍有 $q$-a.s. 为零的 gauge 冗余 | — | 【推导】命题 4b（V1.2 修正） |
| 加性 → 乘性/仿射 | 无（推论 M：$M=I$ on $\mathrm{span}\{s\}$，$c=\bar s$）；$M\neq I$ 属于目标变换 | — | 【推导】V1.1 新增 |
| 奖励无关 → 奖励依赖 | baseline 自由（保持 T2）；非线性/动作依赖改变估计量；tilt 以偏差换方差 | 03/06/01/11 大量 | 部分覆盖 |
| 精确 $q$ → 估计 $q$ | 一阶偏差，无 Neyman 正交性；系统误差不可被 cross-fitting 消除 | 04 top-k、05 MC centering | 部分覆盖（方向三） |
| 保持估计量 → 偏差预算 | 一般 bias-variance 前沿 | 大量启发式 | 最低优先级 |

**方向一结论（V1.1 修正）**：唯一性命题本身没有错，但它是"给定 DF2 + 逐前缀"的公理唯一性；真正的问题是**公理的选择**。逐 token 放松到 DF1 得到零均值变换类；聚合放松不产生统计自由度（命题 4b）；乘性/仿射放松同样塌缩（推论 M）；奖励依赖与测度改变才是文献中真实发生的事。这个边界图本身就是本轮第一个可写的理论结果。

---

## 3. 方向二：扩大估计器函数空间——刚性之后还剩什么

### 3.1 一般化 Score Estimator 的形式定义

**定义 1（GSE；【推导/形式化】）**
一个 token-causal 的一般化 score estimator 是
$$\hat g=\sum_{t=1}^T F_t\big(R,\,h_t,\,y_t;\,p_\theta,\,q\big)\in\mathbb R^d,$$
满足：

- **(C1) 因果与可计算**：$F_t$ 只依赖 $(h_t,y_t,R,q(\cdot\mid h_t),p_\theta(\cdot\mid h_t))$；不直接使用 $y_{>t}$（$R$ 作为整条轨迹的结果是允许的）。
- **(C2) 漂移消除（DF1）**：对任意常数 $c$，$\mathbb E_q[F_t(R\equiv c)\mid h_t]=0$。
- **(C3) 估计量目标**：$\mathbb E_q[\hat g]=\mathcal T$，其中 $\mathcal T\in\{\mathrm{T1},\mathrm{T2},\mathrm{T3}\}$。
- **(C4) 有限二阶矩**。

> 定义刻意把"目标"保留为显式参数。**不声明目标的"最优"没有意义**——这是文献中最常见的隐含假设。

**命题 4（T2 下的逐 Token 刚性与聚合估计量唯一性；【推导】；V1.2 修正）**
设 $F_t=R T_t$，其中 $T_t=T_t(h_t,y_t)$ 不依赖奖励。

(a) **逐 Token 保持**：若对每个 $t$、每个前缀 $h_t$ 和所有有界奖励 $R$，均要求
$$\mathbb E_q[R T_t\mid h_t]=\operatorname{Cov}_q(R,s_t\mid h_t),$$
则由定理 R，$T_t=s_t-\bar s_t$，$q$-几乎处处成立。

(b) **聚合保持**：若只要求
$$\mathbb E_q\left[R\sum_t T_t\right]
=\sum_t\mathbb E_q[\operatorname{Cov}_q(R,s_t\mid h_t)]$$
对所有有界、可测的序列奖励 $R$ 成立，则
$$\boxed{\sum_t(T_t-\tilde s_t)=0\quad Q\text{-a.s.},\qquad \tilde s_t=s_t-\bar s_t.}$$
证明：由 SC 的协方差恒等式，右侧等于 $\mathbb E_q[R\sum_t\tilde s_t]$。令 $D=\sum_t(T_t-\tilde s_t)$，则 $E_q[RD]=0$ 对所有有界标量 $R$ 成立。逐坐标取 $R=\operatorname{sign}(D_j)$（或截断版本），得到 $D_j=0$，故 $D=0$，$Q$-a.s. $\square$

(c) **聚合分解的规范冗余**：命题 (b) 不推出每个 $T_t=\tilde s_t$。例如 $T=2$ 时，允许 $\Delta_1=g(y_1)$、$\Delta_2=-g(y_1)$；两项在每条轨迹上抵消，聚合估计量完全不变。这是分解不唯一，不是新的统计估计器自由度。

(d) **受限奖励类**：若只对某个受限奖励类要求聚合等式，则只能推出 $D$ 与该奖励类正交；一般不能推出 $D=0$。例如固定前缀下只允许满足 $E_q[R\mid h]=0$ 的奖励时，加入前缀可测常向量可能落入相应零空间，但通常不满足 DF1。

**重要区分**：逐 Token 保持 (a) 比聚合保持 (b) 更强。聚合保持只钉死总和，保留 token 分解的 gauge freedom；它不产生不同的聚合样本估计量。原 V1.1 的证明曾错误地把其他 Token 项视为已由定理 R 消去，现已删除。

因此，"扩大函数空间"只有五条逃逸路径：

| 代号 | 放松 | 进入的轴 |
|---|---|---|
| E1 | 放松 (C3)：改变目标或接受偏差 | 轴 0 / 轴 4 |
| E2 | 允许 $F_t$ 非线性依赖 $R$ | 轴 1 |
| E3 | 把 (C2) 从逐 Token 放松为聚合 | 轴 3——命题 4b：聚合样本估计量不变，仅余 token 分解的 gauge 冗余 |
| E4 | 改变 (C2)/(C3) 中的测度 $q\to q_w$ | 轴 2 |
| E5 | 允许 $q$ 的估计误差 | 轴 5 |

### 3.2 二因子恒等式：分数中心与奖励变换的边界

**定理 F′（二因子恒等式；【推导】）**
固定前缀 $h_t$。令 $\psi=\psi(R,h_t,y_t)$ 为可积标量，$c=c(h_t)$ 为前缀可测向量，$x=s_t-c$。则
$$\boxed{E_q[\psi x\mid h_t]=\operatorname{Cov}_q(\psi,s_t\mid h_t)+E_q[\psi\mid h_t](\bar s_t-c).}$$
证明：展开 $E[\psi(s-c)]$ 并使用条件协方差定义。$\square$

**推论 F2（对所有奖励侧测试函数保持协方差的中心唯一性）**
若要求对所有有界标量 $\psi$ 都有
$$E_q[\psi(s_t-c)\mid h_t]=\operatorname{Cov}_q(\psi,s_t\mid h_t),$$
则取 $\psi\equiv1$ 得 $c=\bar s_t$。反之 $c=\bar s_t$ 时恒等式成立。若另有 $x'$ 满足 $E_q[x'\mid h_t]=0$ 且对所有有界 $\psi$ 有 $E_q[\psi x'\mid h_t]=\operatorname{Cov}_q(\psi,s_t\mid h_t)$，则由有界测试函数的分离性 $x'=s_t-\bar s_t$，$q$-a.s.

**(F3) 奖励侧变换的准确结论**

(i) 若 $b(h_t)$ 对当前动作在给定 $h_t$ 下可测（或由独立辅助样本估计），则
$$E_q[(R-b(h_t))(s_t-\bar s_t)\mid h_t]=\operatorname{Cov}_q(R,s_t\mid h_t).$$
这里不要求 $E_q[R-b\mid h_t]=0$；成立原因是 $E_q[s_t-\bar s_t\mid h_t]=0$。因此任意合规的前缀 baseline 保持 T2，只改变方差。

(ii) 若 $\psi=\varphi(R,h_t)$，则估计量为 $\operatorname{Cov}_q(\varphi(R,h_t),s_t\mid h_t)$。当 $R\equiv c_0$ 时，$\varphi(c_0,h_t)$ 前缀可测，故 $E_q[\varphi(c_0,h_t)(s_t-\bar s_t)\mid h_t]=0$；DF1 成立，但目标通常改变。

(iii) 若 $\psi=\psi(R,h_t,y_t)$ 依赖当前动作，则在 $R\equiv c_0$ 时 DF1 成立的准确条件为
$$\operatorname{Cov}_q(\psi(c_0,h_t,y_t),s_t\mid h_t)=0.$$
“与 $s_t$ 独立”是充分条件之一，但不是必要条件。

**(F4) 适用范围**
以上是乘积 ansatz $\psi x$ 的恒等式，不是对所有一般化估计器的完整分解。对固定奖励 $R$，满足 $E_q[RT\mid h]=\operatorname{Cov}_q(R,s\mid h)$ 的 $T$ 形成一个仿射约束集；若要求对所有奖励同时成立，则回到定理 R 的刚性类。精确 IS 属于测度改变，不应混入此乘积 ansatz。

| $\psi_t$ | $x_t$ | 条件期望 | 边界 |
|---|---|---|---|
| $R$ | $s_t-\bar s_t$ | T2 | SC |
| $R-b(h_t)$ | $s_t-\bar s_t$ | T2 | 前缀 baseline 保持 estimand |
| $\varphi(R,h_t)$ | $s_t-\bar s_t$ | $\operatorname{Cov}_q(\varphi,s_t\mid h_t)$ | DF1 保持，estimand 改变 |
| $\psi(R,h_t,y_t)$ | $s_t-\bar s_t$ | $\operatorname{Cov}_q(\psi,s_t\mid h_t)$ | DF1 需额外的零协方差条件 |

**与 06 Prop. 5 的边界**：06 已证明有限样本协方差估计中，中心化 $X$ 或中心化 $Y$ 可得到相同的样本估计量。这是【已有】结果。本节不把该等价性声称为新贡献；本节只给出总体条件恒等式及其对动作依赖变换的准确限制。分数侧唯一性仍由定理 R / F2 的量词和奖励类条件决定。
### 3.3 真正的自由度：六个轴（0–5；V1.1 修正）

| 轴 | 内容 | 代表工作 | 覆盖程度 | 在 TIM+SC 下的缺口 |
|---|---|---|---|---|
| 0 | **估计量目标**：T1 / T2 / T3 | 04 明确区分；06 用协方差框架 | 概念已提出，未被当作设计变量 | "选哪个目标"没有理论 |
| 1 | **奖励侧**：baseline、非线性 $\psi$、动作依赖 CV | 03, 06, 01, 09, 11, 2610.04766 | 高 | 与 SC 的组合已较多（06 专门讨论） |
| 2 | **测度侧**：IS/TIS、序列权重、running ratio、stop/clip | 04 §A.2, 08, 07, 05, 10, 12, 13, 14 | 高 | 随机权重下的估计量映射（T3）缺少统一公式——§1.5 给出 |
| 3 | **逐 token → 聚合 / 加性项**：聚合 DF2 钉死总和，但 token 分解仍有 gauge 冗余；另有独立的零均值加性 CV 子空间 | 09, 01 App. C, 2610.04766 | 中（一般 RL/黑盒设定） | 可实现 CV 子空间与严格 SC 的关系尚未解决；方向四重新定位 |
| 4 | **估计量放松 / 偏差预算** | 大量启发式（clip、normalize） | 高但零散 | 按用户指示：最低优先级 |
| 5 | **估计与近似**：top-k 尾部、MC centering、cross-fitting | 04 §4.1, 05, 14 | 中 | 正交性/一阶偏差未刻画（方向三） |

### 3.4 "已有等价方法"清单：五个看似新方法的边界

**(a) 逐动作缩放 $s_t\mapsto\lambda(h_t,y_t)s_t$。**
未经重新中心化时，DF1 要求 $E_q[\lambda s_t\mid h_t]=0$，一般不成立。若改为
$$T_\lambda=\lambda s_t-E_q[\lambda s_t\mid h_t],$$
则 DF1 成立，但估计量变为 $\operatorname{Cov}_q(R,\lambda s_t\mid h_t)$，通常不等于 T2。只有当 $T_\lambda=s_t-\bar s_t$（$q$-a.s.）时才保持原 T2；这由定理 R 刻画。

**(b) 分数归一化或裁剪。**
直接使用 $s_t/\|s_t\|$、$\operatorname{clip}(s_t)$ 或逐动作缩放后的分数，一般不再具有零条件均值。若对变换后的分数重新减去其 $q$-条件均值，则得到新的协方差 estimand，而不是自动获得原 T2 的无偏估计。

**(c) 掩码 / 截断。**
直接令 $T=m(y_t)s_t$（$m\in\{0,1\}$）通常破坏 DF1。重新中心化 $m s_t$ 可以恢复零条件均值，但目标变为 $\operatorname{Cov}_q(R,m s_t\mid h_t)$。这与原始 T2 不同；若同时使用 IS/TIS 权重，还必须按 §1.5 重新计算 estimand。

**(d) 前缀可测乘子 $m(h_t)$。**
$T=m(h_t)(s_t-\bar s_t)$ 保持 DF1，但估计量变为 $E_q[m(h_t)\operatorname{Cov}_q(R,s_t\mid h_t)]$，属于前缀重加权目标。除非 $m=1$（或在目标协方差为零的区域任意），它不保持原 T2。

**(e) 组内归一化 / 序列级权重（GRPO、GSPO、Seq-TIS、TOPR、TRM）。**
这些方法主要改变奖励侧统计量、测度或序列权重，不应笼统归为分数侧变换。06 Prop. 10/11 已建立特定 group estimator 的等价关系；08 则对序列级权重构造了精确中心化。若权重经过 clipping，须单独检查归一化常数与偏差。

**清单结论**：乘法、归一化和 mask 不是自动成立的“无偏分数自由度”。必须先检验 DF1，再明确改变后的 estimand。
### 3.5 方向二结论

1. 在"T2 + 奖励无关 + 逐 token"的类里，估计器函数空间是**刚性**的（定理 R）。
2. 真正的自由度是六个轴（0–5），其中轴 1/2/5 已被大量覆盖；轴 3 的分数侧聚合自由度被命题 4b 排除，剩下的是零均值加性 CV（§5.6）与奖励侧跨 token 方差；轴 4 是低优先级；轴 0 是概念选择。
3. 因此，"扩大估计器函数空间"的正确提法不是"寻找更复杂的 $s$ 的变换"，而是：**选择估计量目标（轴 0）、选择测度（轴 2）、选择跨 token 耦合（轴 3）、选择估计方案（轴 5）**。
4. 任何声称"新的分数变换"的工作，必须回答：它对应 $(B,\lambda)$ 中的哪个点？它的估计量与 T2 的差是什么？否则它只是上述五类坍缩之一。

---

## 4. 方向三：这是不是一个非参数统计问题？

### 4.1 人口层面的答案：SC 是 $L^2(q)$ 投影的残差

在 $L^2(q)$（向量值、平方可积）中，令 $\mathcal H_t$ 为所有 $h_t$-可测函数的闭子空间。条件期望就是正交投影：
$$\Pi_{\mathcal H_t}s_t=\mathbb E_q[s_t\mid h_t]=\bar s_t.$$
因此 SC 的分数因子恰是投影残差：
$$s_t-\bar s_t=(I-\Pi_{\mathcal H_t})s_t.$$
命题 1 的唯一性 = 正交投影的唯一性；定理 R 的刚性 = 在"对所有奖励保持协方差"的约束下，唯一可行的投影残差。

**这一步的"非参数"含量**：函数空间确实是无限维的，投影确实是对 $\sigma$-代数进行的；**但测度 $q$ 与函数 $s$ 都是已知的**（$s$ 由 $p_\theta$ 直接算出，$q$ 由引擎 top-k 给出），所以这个投影**没有估计误差、没有样本量、没有光滑性、没有收敛速率**。它不是经典非参数回归，而是"已知测度上的精确投影"。

这一区分不是文字游戏：它决定了后续所有"统计"问题的位置——统计性只可能来自 $q$ 的未知部分或权重 $R$ 的未知分布，而不来自中心化本身。

### 4.2 二阶矩最优 = 倾斜测度下的投影；方差最优不是投影（V1.1 修正）

命题 3 的三个对象只有第一个是"倾斜测度下的投影"：

- **二阶矩最优**：$c^\star=\mathbb E_{q_R}[s_t\mid h_t]$，$q_R\propto qR^2$，即 $c^\star=\Pi_{\mathcal H_t}^{L^2(q_R)}s_t$。它最小化 $\mathbb E_q[R^2\|s-c\|^2\mid h]$，但**不**最小化方差，也**不**保持 T2。
- **无约束方差最优**：$c_{\mathrm{var}}=\mathbb E_q[R(R-\mu)s_t\mid h]/\mathrm{Var}_q(R\mid h)$。权重 $R(R-\mu)$ 有符号，**不存在**对应的概率测度——它不是任何 Hilbert 空间上的投影。
- **保持 T2 的约束最优**：$\mu\neq0$ 时唯一解 $c=\bar s$；倾斜自由为零。

$\bar s_t=\Pi_{\mathcal H_t}^{L^2(q)}s_t$（SC，T2 精确）与 $c^\star=\Pi_{\mathcal H_t}^{L^2(q_R)}s_t$（二阶矩最小，T2 有偏）之间的"夹角"由 $\mathrm{Cov}_q(R^2,s_t\mid h_t)$ 度量，价格公式（命题 3a）给出精确差额。"选哪个投影就是选哪个测度"这个口号**只对二阶矩族成立**；把它推广到"方差最优"是把有符号权重误读成测度。这是方向三与方向一的连接点，也是 V1.0 在此处表述过宽的地方。

### 4.3 估计层面的答案：$q$ 的 plug-in 偏差是一阶的，且没有正交性

实际中 $q$ 只被部分知道（top-k + 尾部模型，或 Monte Carlo）。设 $\hat c$ 是 $c=\bar s_t$ 的估计，$\delta=\hat c-c$。

**命题 5（精确偏差与半参数非正交性；【推导】；V1.1 修正）**
设 $\delta=\hat c-c$。则**恒有**
$$\mathbb E_q[R(s_t-\hat c)\mid h_t]-\mathbb E_q[R(s_t-c)\mid h_t]=-\mathbb E_q[R\mid h_t]\,\delta.$$
没有高阶项。于是：
1. **不存在 Neyman 正交性**：偏差对 $\delta$ 的导数是 $-\mathbb E_q[R\mid h_t]$，一般不消失；plug-in 误差 $O(\varepsilon)$ 直接产生 $O(\varepsilon)$ 偏差。
2. **cross-fitting 的精确作用（V1.0 表述过宽，此处修正）**：若 $\hat c$ 来自独立样本且**条件无偏**（$\mathbb E[\delta\mid h_t]=0$），则偏差的无条件期望为零——cross-fitting 消除的是这部分**估计噪声**。但若 $\delta$ 含系统性成分（top-k 截断、尾部模型误设，$\mathbb E[\delta\mid h_t]\neq0$），偏差为 $-\mathbb E_q[\mathbb E_q[R\mid h_t]\,\mathbb E[\delta\mid h_t]]$，**不随样本量或样本分割消失**。正确的说法不是"cross-fitting 无效"，而是：**它救不了系统误差**。
3. 偏差可任意大：$\mathbb E_q[R\mid h_t]$ 大的前缀放大 $\delta$。

**命题 6（奖励基线对中心估计误差的正交化；限定构造下的结论）**
同时减去奖励基线 $b(h_t)$ 后，偏差变为
$$-\mathbb E_q\big[(\mathbb E_q[R\mid h_t]-b(h_t))\,\delta\mid h_t\big].$$
- $b=\mathbb E_q[R\mid h_t]$：对**任意** $\hat c$ 偏差恒为零；
- 近似 critic：Cauchy–Schwarz，$|\text{bias}|\le\|\mathbb E_q[R\mid\cdot]-b\|_{L^2(q)}\,\|\delta\|_{L^2(q)}$，即二阶小量；
- 且由 F3-i，合规的前缀可测 $b$ 不改变 T2 estimand；但估计 $b$ 仍有计算与统计成本。

**准确含义**：在当前 plug-in 中心化估计器 $(R-b)(s-\hat c)$ 中，取 $b=E_q[R\mid h]$ 可以消除关于中心误差 $\delta$ 的一阶项。这是一个充分的正交化构造，不证明所有正交化都必须使用 critic，也不证明该 critic 是完整梯度方差最优控制变量。Doob 投影与可实现 Score baseline 的区别见 §5.6。

### 4.4 判断：是否属于非参数统计问题，取决于观测模型

不能仅凭人口层面的投影公式，把整个研究定性为“不是非参数统计问题”。应区分三个层次：

| 层次 | 数学对象 | 统计属性取决于什么 |
|---|---|---|
| 人口层面 | $\bar s_t=E_q[s_t\mid h_t]$，即 $L^2(q)$ 投影 | 若 $q$ 完全已知且词表有限，中心可精确求和；此时没有中心估计误差 |
| 有限样本/部分概率可见 | 由 sampler draws、top-k 概率或尾部模型估计 $\bar s_t$ | 若条件分布由有限维参数模型描述，可能是参数/半参数估计；若需从样本学习一般条件期望，则可能是非参数回归/条件矩估计 |
| 序列联合优化 | 鞅差子空间上的二次型与线性约束 | 属于泛函优化；是否需要非参数统计工具取决于未来奖励条件矩能否从数据估计 |

因此，当前最准确的结论是：**SC 的人口中心是一个条件期望投影；中心的实际估计问题可能是参数、半参数或非参数问题，取决于 sampler 概率的可观测方式、尾部建模假设和样本结构。** 需要先明确 observation model，才能选择统计框架。

### 4.4.1 投影与 plug-in 的边界

在 $q$ 已知时，$\bar s_t$ 是精确条件期望，不需要估计。若只获得 top-k 概率或辅助采样，则令 $\hat c=\bar s_t+\delta$。有
$$E_q[R(s_t-\hat c)\mid h_t]-E_q[R(s_t-\bar s_t)\mid h_t]=-E_q[R\mid h_t]\delta.$$
该误差对 $\delta$ 一般是一阶的。独立辅助样本和 cross-fitting 可以控制估计噪声及依赖，但不能自动消除系统性尾部模型误差。

奖励基线 $b(h_t)$ 可将残差改写为 $(R-b)(s_t-\hat c)$，其中心误差项为 $-(E_q[R\mid h_t]-b(h_t))\delta$。精确 $b=E_q[R\mid h_t]$ 可消除该项；近似 $b$ 则留下乘积误差。这个结论只针对该构造，不足以推出“所有稳健化都必然需要 critic”。
### 4.5 反例与边界

1. **"需要非参数估计"的反例**：$q$ 已知时，$\bar s_t$ 可在每个前缀用 $O(V)$ 次运算精确算出（实际用 top-k + 尾部重标定，04 §4.1），样本复杂度为零。此时"非参数回归"没有任何数据可回归。
2. **"cross-fitting 能救 plug-in"的反例（V1.1 精确化）**：取 $\delta(h)\equiv\varepsilon$（系统性误差，如 top-k 尾部被整体低估）；即使 $\hat c$ 由独立样本估计，偏差 $-\varepsilon\,\mathbb E_q[\mathbb E_q[R\mid h]]$ 也不随样本量消失。注意反例必须落在**系统误差**上：若 $\mathbb E[\delta\mid h]=0$，独立样本估计确实使偏差均值为零——这正是 V1.0 笼统表述"cross-fitting 无效"过宽的原因。
3. **"倾斜投影是 drift-free"的反例（V1.1 精确化）**：$V=2$ 例子中 $c^\star$ 使估计量均值从 $\tfrac12 v$ 变为 $0$；$V=3$ 例子进一步说明 $c^\star=(4/5,1/5)$ 甚至**不是方差最优**（$c_{\mathrm{var}}=(1,0)$，方差差 $4/75$）。二阶矩最优、方差最优、T2 保持是三个不同对象，V1.0 把第一个称为"方差最优"是错的。
4. **"$q$ 的误差只是小问题"的反例**：05 报告的 agentic / staleness 失败模式说明，$q$ 的结构性误差（不只是尾部）可以让中心化本身失效；这不是统计误差，而是测度错误。

### 4.6 方向三结论

- 人口层面，SC 是 $L^2(q)$ 条件期望投影的残差；二阶矩最优中心化是 $L^2(q_R)$ 投影；无约束方差最优一般对应有符号权重，不是概率测度投影。
- 若 $q$ 完全已知且有限动作可枚举，中心化不是统计估计问题；若 $q$ 只部分可见或需要从样本估计，问题可能属于参数、半参数或非参数统计，必须由 observation model 决定。
- plug-in 中心误差通常产生一阶偏差；cross-fitting 可控制估计噪声，但不消除系统误差。奖励基线可以在特定构造下正交化该误差，但不能据此声称所有稳健化都等价于 critic。
- 本方向的主要价值是界定估计问题，而不是单独作为主论文创新。
---

## 5. 方向四：完整梯度方差，而不是单步方差

### 5.1 完整方差的分解

对严格 SC，令 $x_t=s_t-\bar s_t$，则 $E_q[x_t\mid h_t]=0$，$\hat g_{SC}=\sum_t R x_t$，且 $\mu=E_q[\hat g_{SC}]=\mathcal C_q(R)$。因此
$$\operatorname{Var}_q(\hat g_{SC})=E_q\left[R^2\left\|\sum_t x_t\right\|^2\right]-\|\mu\|^2.$$
展开：
$$E_q\left[R^2\left\|\sum_t x_t\right\|^2\right]=\sum_tE_q[R^2\|x_t\|^2]+2\sum_{t<u}E_q[R^2x_t^\top x_u].$$

**关键结构（跨项公式；【推导】）**：对 $t<u$，$x_t$ 是 $h_u$-可测的，且 $E_q[x_u\mid h_u]=0$，故
$$E_q[R^2x_t^\top x_u]=E_q\left[x_t^\top\operatorname{Cov}_q(R^2,x_u\mid h_u)\right].$$

**边界**：在严格加性类 $x_t=s_t-c_t(h_t)$ 中，DF1 已强制 $c_t=\bar s_t$，所以不存在继续优化 $c_t$ 的自由度。若把 $x_t$ 放宽为任意鞅差，则进入 §5.3 的一般估计器类；这不再是单纯的 Score Centering。

- 若 $R^2$ 对 $h_u$ 可测，则跨项为零。这是充分条件，不是必要条件。
- 跨项为零的精确判据是 $E_q[x_t^\top\operatorname{Cov}_q(R^2,x_u\mid h_u)]=0$。
- 对终端奖励，跨项一般可能非零，但不存在对所有环境都必然非零的结论。

这说明 SC 使每个 $x_t$ 成为鞅差，但不意味着完整梯度方差可以按 Token 相加。
### 5.2 反例：单步方差下降，完整方差上升（【反例】，可手算）

$T=2$，二值动作，$d=1$，$q$ 在 $\{+,-\}^2$ 上均匀，$s_1=a,\ s_2=b$（$a,b\in\{\pm1\}$；可由缩放后的 Bernoulli logit 参数化实现），$R=\mathbf 1\{a\neq b\}$。
此时 $p=q$（on-policy），$\bar s=0$，SC 是恒等变换；唯一的旋钮是奖励基线 $B$。

| 方案 | 估计量取值（四种结果） | 单步目标 $\sum_t\mathbb E[(R-B)^2s_t^2]$ | 完整方差 |
|---|---|---|---|
| $B=0$（无基线） | $(+,+):0$；$(+,-):0$；$(-,+):0$；$(-,-):0$ | $2\times\tfrac12=1$ | $\mathbf 0$ |
| $B=\tfrac12$（单步最优） | $(+,+):-1$；$(+,-):0$；$(-,+):0$；$(-,-):+1$ | $2\times\tfrac14=\tfrac12$ | $\mathbf{\tfrac12}$ |

无基线时，奖励非零的两种结果恰好满足 $s_1+s_2=0$，完整梯度**逐点为零**；单步最优基线把每一步的均方误差减半，却破坏了这种跨 token 抵消，使完整方差从 $0$ 升到 $\tfrac12$。

> 这个例子是构造性的、on-policy 的，因此它只检验"单步 vs 完整"的逻辑，不涉及 TIM。它不是对某个具体算法的实验反驳，而是对"用单步目标替代完整目标"这一推理的反例。
> 需要强调：OTB（01）的精确基线 Eq. (29)–(30) **本身包含跨 token 项**；其单步形式来自 Gradient Consistency（Eq. 31–32）与 Future Energy Homogeneity（Assumption C.2）两个近似。因此本反例针对的是**近似后的单步目标**，不是 OTB 的精确推导。

**非零失配下的同一现象（P5b；V1.2 精确数值）**
$V=2$，单 logit 参数化：训练器 $p(1)=0.3$，采样器 $q(1)=0.7$（每 Token 独立，$q\ne p$）；$s^p(1)=0.7$，$s^p(0)=-0.3$，$\bar s=0.4$，$x=s^p-\bar s\in\{0.3,-0.7\}$；$R=\mathbf1\{a\ne b\}$；估计量族 $G_B=(R-B)(x_1+x_2)$。轨迹概率：$00:0.09$，$01:0.21$，$10:0.21$，$11:0.49$。

- 目标（SC 估计量的 T2 均值）$=-21/125=-0.168$，对所有 $B$ 不变。
- 完整方差：$\operatorname{Var}(G_B)=0.42B^2-0.1344B+0.038976$；最优 $B_{full}=0.16$，最小方差 $0.028224$；$\operatorname{Var}(0)=0.038976$，$\operatorname{Var}(0.58)=0.102312$。
- 单步目标按定义 $L(B)=\sum_tE_q[(R-B)^2x_t^2]$：
$$L(B)=0.2436-0.4872B+0.42B^2,$$
最优 $B_{step}=0.58$，最小值 $0.102312$（$L(0)=0.2436$）。注意该最优点不等于 $E_q[R]=0.42$，因为权重 $x_t^2$ 与奖励相关。
- **方向反转**：$B:0\to0.58$ 使单步目标 $0.2436\to0.102312$（下降），完整方差 $0.038976\to0.102312$（上升）。
P5b 与 P5a 的差别包括策略失配和 Score 数值，结论方向相同：**逐 Token 单步目标的最优 baseline 不一定是完整梯度方差的最优 baseline，两者可以方向相反**。这只是构造性逻辑反例，不说明真实训练中通常如此。

### 5.3 两个不同的问题：严格 SC 类与一般鞅差估计器类

**类 A：加性 Score Centering。** 若限定 $x_t=s_t-c_t(h_t)$ 且要求 DF1：
$$E_q[x_t\mid h_t]=0,$$
则必有 $c_t(h_t)=\bar s_t(h_t)$。因此，在这个严格的加性 SC 类里，$x_t$ 已被唯一确定；不能一边保留该形式和 DF1，一边把 $x_t$ 当作任意可优化变量。

**类 B：一般鞅差估计器。** 若放宽为任意
$$x_t\in\mathcal M_t:=\{x\in L^2(\sigma(h_{t+1})):\ E_q[x\mid h_t]=0\},$$
并对一个固定目标 $\mu$ 加上聚合约束 $E_q[R\sum_t x_t]=\mu$，则可以写出 oracle 级问题：
$$\min_{x_t\in\mathcal M_t} E_q\left[R^2\left\|\sum_t x_t\right\|^2\right]
\quad\text{s.t.}\quad E_q\left[R\sum_t x_t\right]=\mu.$$
这是更一般的 martingale-difference estimator / control-variate 问题，**不再等同于对 Score Function 做一个变换**。其解是否存在、是否唯一、是否能由可观测信息计算、是否需要价值函数或条件矩估计，均未解决。不能把这个 oracle 问题直接称为“SC 的新最优解”。

在类 B 中，SC 的 $x_t=s_t-\bar s_t$ 是一个可行点（当目标 $\mu$ 取 T2 时），所以 oracle 最优值不高于 SC 的方差；但这只是一个宽松下界，不代表可实现算法。

**跨 Token 项**仍由 §5.1 的条件协方差公式精确刻画。它说明局部目标不能替代整体目标，但不自动给出可计算的改进方法。
### 5.4 与最近工作的精确边界

| 工作 | 已覆盖 | 未覆盖 / 本项目的差异 |
|---|---|---|
| 09 TrajCV | 轨迹级 CV 分解；per-state baseline 留下跨时间耦合 | 无 TIM；无 SC；无 $R^2$-协方差公式 |
| 01 OTB App. C | 精确 $B_t^\star$ 含跨 Token 项（Eq. 29–30）；用 Gradient Consistency + Future Energy Homogeneity 近似（Eq. 31–34） | 奖励侧 baseline；其近似方案与本项目的一般鞅差 oracle 类相邻，但未直接给出本项目定义的可实现估计器类 |
| 2610.04766 | 共享参数下逐动作最优 $\neq$ 整体最优；残差方差按动作精确分解；闭式投影修正（Thm 4.4/4.5） | 黑盒反馈、无偏 CV 类；无 TIM；无 DF1/DF2；无鞅结构 |
| 06 Prop. 14–15 | 协方差估计量在 token/序列级的等价与偏差 | 不涉及完整梯度方差的联合优化 |
| 08 Thm 1 | 序列级精确中心化（含权重与停止） | 逐 token 精确；不优化跨 token 方差 |

**结论**：跨 token 耦合的"现象"已被多方触及（09、01 App. C、2610.04766），但**"TIM 下 DF1 约束 + 完整梯度方差 + 跨项判据"这一组合没有被系统处理**。这是一个真实但拥挤的 gap：新颖性必须靠"精确结构 + 可计算近似 + 与 OTB/投影修正的明确关系"来建立，而不能靠"发现了跨 token 耦合"本身。

> **V1.1 补充**：按 §5.6 的统一表述，09 与 01 的轨迹级控制变量都属于"零均值加性项"；它们与 SC 相容而非竞争。这既降低了本方向的撞车风险，也压缩了措辞空间：新颖性必须落在"加性 CV 的 Doob 结构 × 逐 token DF1 的联合分解"上，而不是"跨 token 耦合"的存在性本身。

### 5.5 开放问题（候选方案 B 的核心）

1. **精确解的结构**：终端二值奖励、序列级奖励、Markov 奖励下，联合最优是否有闭式或半闭式？一阶条件能否化为反向递归？
2. **可计算近似**：$\mathrm{Cov}_q(R^2,x_u\mid h_u)$ 需要未来奖励的二阶统计；能否用 realized return/energy 做因果代理（类似 OTB 的 $W_t$），并给出误差界？
3. **与停止/截断的交互**：08 的 optional stopping 改变了 $\mathcal M_t$ 的结构（停时 $\sigma$-代数），联合最优在停时下如何定义？
4. **经验相关性**：构造性反例中的增益在真实 LLM 训练中是否显著？这需要实验，本轮不做。

### 5.6 零均值加性控制变量与 Doob 投影：正确边界（V1.2 修正）

对任意估计量 $\hat g$，若加入随机向量 $C$ 且 $E_q[C]=0$，则 $E_q[\hat g+C]=E_q[\hat g]$。这给出一个比“改变 Score Function”更宽的加性 control-variate 方向。

**Doob 投影基准（标准事实）**：给定子-$\sigma$-代数 $\mathcal G$，在所有 $\mathcal G$-可测且均值为零的 $C$ 中，最小化 $E\|\hat g+C-E\hat g\|^2$ 的解为
$$C^*=-\big(E[\hat g\mid\mathcal G]-E[\hat g]\big),$$
最小方差为 $E[\operatorname{tr}\operatorname{Cov}(\hat g\mid\mathcal G)]$。这是一个**oracle 投影基准**：若 $\mathcal G$ 包含完整轨迹且 $\hat g$ 本身可由该轨迹确定，投影会退化为把估计量变成常数；这样的 $C^*$ 通常依赖完整奖励，不是可直接执行的在线控制变量。

**与 Score Baseline 的区别**：令 $x_t=s_t-\bar s_t$。前缀基线产生的加性项为
$$C_b=-\sum_t b_t(h_t)x_t.$$
每一项满足 $E_q[b_t(h_t)x_t\mid h_t]=0$，所以 $E_q[C_b]=0$。但 $b_t(h_t)x_t$ 依赖当前动作 $y_t$，不是 $h_t$-可测随机变量；因此它不是简单的 $\mathcal G=\sigma(h_t)$ 上 Doob 投影。它属于一个受限的 martingale-difference control-variate 子空间。

精确价值基线 $b_t(h_t)=E_q[R\mid h_t]$ 可以构造 reward-centered update，并在中心估计误差分析中消除相应的一阶项；但它**不自动等于完整梯度方差下的最优 $b_t$**，因为不同时间步仍存在跨项。真正的方差最优基线需要在指定的可实现控制变量子空间内解联合正规方程。

因此，本节只建立三个层次：
1. 任意零均值加性控制变量保持期望；
2. Doob 投影给出给定信息集下的 oracle 下界；
3. Score baseline 是受限的鞅差控制变量族，其最优性需单独推导。

V1.1 曾把 $C_b$ 错称为 $h_t$-可测，并把 $-(E[R x_t\mid h_t]-E[R x_t])$ 等同于 $(E[R\mid h_t]-\mu_t)x_t$。该等式一般不成立，现已删除。
---

## 6. 相关工作对比矩阵（与四方向相关的行）

完整机器可读矩阵（含 DOI/arXiv、证据等级、原文位置）见 `literature_notes/paper_matrix.csv`。此处只保留对四个方向的判定有直接影响的行。

| 工作 | 设定 | 与本项目相关的结果 | 证据位置 | 覆盖方向 | 留下的空间 |
|---|---|---|---|---|---|
| 04 SC（2609.20807） | TIM，$q\neq p$，序列级奖励 | 漂移分解 $\mathbb E_q[Rs\mid h]=\mathbb E_q[R\mid h]\bar s+\mathrm{Cov}_q(R,s\mid h)$；SC 估计量；IS 组合；top-k 分数 | Eq. (3)–(5)，§A.2，§4.1 | D1 前提、D2 估计量、D4（top-k 估计误差） | 把 $c=\bar s$ 当作给定；未刻画"哪些变换是合法的"；未讨论中心化的方差最优性 |
| 06 Baselines and SC（2610.22263） | 以 TIM / policy staleness 为背景的协方差估计与 baseline 分析 | 最优 baseline、协方差估计量族、token/序列级等价与偏差 | Abstract；Props. 5, 8–11, 14–15；Eq. (21) | D1/D2 奖励侧、D4（token/序列关系） | 讨论 TIM 与 regularized IS；未给出一般 score-transform admissible class，也未解决完整梯度方差优化 |
| 03 Greensmith（NeurIPS 2001） | 经典 PG baseline | 最优状态 baseline $b^\star=\mathbb E[(\nabla\mu/\mu)^2R\mid s]/\mathbb E[(\nabla\mu/\mu)^2\mid s]$ | Thm 4 | D2 奖励侧 | 无 TIM、无跨 token |
| 01 OTB（2602.07078） | 长序列 LLM-RL 的 Token baseline / 方差缩减 | 精确 $B_t^\star$ 含跨 Token 项；Gradient Consistency 与 Future Energy Homogeneity 近似 | App. C Eq. (29)–(34)，Assumption C.2 | D2 奖励侧、D4 | 主要研究长时域方差与 Token baseline；训练-采样差异相关讨论存在，但未覆盖强 staleness / quantization 下的通用 SC 变换类 |
| 08 SeqSC（2612.02448） | 序列级中心化、可选停止、权重 | 序列级精确中心化；与 token 级的关系；停止下的不变性 | Thm 1, Prop. 2, Cor. 1 | D1（$h$ 可以是整条序列）、D2、D4 | 证明"序列级 SC 可行"，但不刻画变换类；不优化跨 token 方差 |
| 05 RSC（2611.21791） | 正则化 SC | 偏差–方差权衡的正则化形式 | Thm C.1, C.2 | D2（放松约束）、D4（最低优先级） | 预设正则强度；不刻画可行集；不解联合优化 |
| 09 TrajCV（1908.03263） | 轨迹级控制变量 | per-state baseline 分解；剩余时间耦合 | 全文 | D4 | 无 TIM、无 SC、无 $R^2$-协方差公式 |
| 2610.04766 | 共享参数下的方差最优 CV | 逐动作最优 $\neq$ 整体最优；残差方差按动作精确分解；闭式投影修正 | Thm 4.4/4.5，§4.1（部分阅读） | D2、D4 | 黑盒无偏 CV 设定；无 TIM、无 DF1、无鞅结构 |
| 11 Action-dependent baselines（1803.07246） | 动作相关 baseline | 动作相关基线的可行性与方差收益 | 全文 | D2 奖励侧 | 经典结果；无 TIM |
| 12 Marginalized IS（NeurIPS 2019） | 离策略评估 | 边缘化 IS 降低方差 | 全文 | D2 测度轴 | 不同问题（OPE） |
| 10 Active IS（RLJ 2024） | 主动 IS | 主动选择行为策略降低 IS 方差 | 全文 | D2 测度轴 | 不同问题 |
| 02 Curse of Horizon（1910.06508） | IS 的 horizon 依赖 | 轨迹长度对 IS 方差的指数影响 | 全文 | D2 测度轴 | 不同问题 |
| 13 Variance-Reduced PG（NeurIPS 2021） | PG 方差缩减综述/分析 | 方差缩减技术的统一视角 | 全文 | D4 | 无 TIM、无 SC |
| 07 Trust Region Masking（2512.23075） | 信任域掩码 | 掩码对梯度估计的影响 | 全文 | 背景 | 与四方向无直接交集 |
| 14 Estimated Behavior Policy IS（2021） | 估计行为策略的 IS | 估计误差对 IS 的影响 | 全文 | D2 测度轴 | 不同问题 |
| DLC（2610.40945） | TIM 校正 | discrepancy/lag 分解、center discrepancy、clip lag ratio、ESS 重同步 | **仅摘要** | 风险提示 | 未读原文，不作 novelty 判断 |
| GRACE（2612.02058） | TIM 校正 | leak 导致的偏差下限；refresh vs truncation | **仅摘要** | 风险提示 | 未读原文，不作 novelty 判断 |
| ABC（2609.36058） | 轨迹级控制变量（advantage-value 形式） | 协方差结构 ↔ return decomposition；与 GRPO 对比 | **仅摘要** | D2 奖励侧 CV 的撞车风险 | 非 TIM 论文；未读原文，不作 novelty 判断 |

**矩阵读出的三点**：

1. **分数侧的"变换类"没有被任何一篇系统刻画**。04 定义 SC，08 把它提升到序列级，05 给它加正则，但没有一篇回答"在什么公理下 SC 是唯一的，放松哪条公理会出现什么"。
2. **奖励侧的 baseline 理论已经非常成熟**（03、06、01、11），且 01 App. C 已经做到含跨 token 项的精确解——这直接压缩了方向二在奖励侧的新颖性。
3. **跨 token 方差**在三篇工作里以不同形式出现（01 App. C 的精确 $B_t^\star$、09 的时间耦合、2610.04766 的投影修正），但**没有一篇在 TIM + 漂移约束下处理它**。

---

## 7. Gap 判定

| 方向 | 已有结论（不可再声称新颖） | 被覆盖的部分 | 真实 gap | 判定 |
|---|---|---|---|---|
| **D1 唯一性** | 前缀可测加性中心化在逐点零均值下唯一（Prop. 1，平凡）；$\mathbb E_q[R(s-\bar s)\mid h]=\mathrm{Cov}_q(R,s\mid h)$（04） | 唯一性本身 | ① 把"唯一性"从逐点陈述升级为**类刻画**（定理 R：奖励无关 + 逐 token + 对所有有界 $R$ 保持 DF2 ⇒ 只能是 $s-\bar s$；含完整假设、两个证明与边界）；② DF1/DF2 的强弱分层；③ $T=Bs+\lambda p$ 分解与秩条件（引理 L：$r=V-1$ 时唯一，$r<V-1$ 时分解失效，附反例）；④ 倾斜投影（命题 3′：二阶矩最优 ≠ 方差最优 ≠ 约束最优）及反例；⑤ 乘性/仿射刚性（推论 M） | **真实但偏窄**：单独不足以成文；作为"负结果/基础定理"很有价值 |
| **D2 函数空间** | 奖励侧 baseline 全部结果（03、06、01、11）；测度轴（04 §A.2、08、10、12、14）；正则化（05）；估计误差（04 top-k、06） | "乘法/非线性/条件变换"的**大部分表面自由度** | ① 定理 F′：$\mathbb E_q[\psi x\mid h]=\mathrm{Cov}_q(\psi,s\mid h)+\mathbb E_q[\psi\mid h](\bar s-c)$；② 聚合保持只钉死总和，token 分解仍有 gauge 冗余；③ 变换后 estimand / DF1 的边界；④ 一般鞅差控制变量的可实现子空间与 Score baseline 的精确关系仍未解决；§5.6 只给出 oracle 投影基准 | **表面上大、实际很窄**："扩大函数空间"这个提法本身需要被修正；真正的 gap 只剩奖励侧跨 token、加性 CV 与 T1–T2 组合 |
| **D3 非参数统计** | SC = $L^2(q)$ 投影残差；二阶矩最优 = $L^2(q_R)$ 倾斜投影（方差最优不是投影）；plug-in 偏差一阶；特定 plug-in 正交化可由 reward baseline 实现 | 投影、plug-in、正交化工具均有成熟理论 | 明确 $q$ 的 observation model，判定中心估计属于参数、半参数或非参数问题；研究可实现的正交化与 nuisance 估计 | **主要价值是界定统计问题；是否构成贡献待定** |
| **D4 完整方差** | 跨 token 耦合现象（01 App. C、09、2610.04766）；逐动作最优 $\neq$ 整体最优（2610.04766） | 现象与部分精确解（奖励侧） | ① 跨项公式 $\mathbb E[R^2x_t^\top x_u]=\mathbb E[x_t^\top\mathrm{Cov}_q(R^2,x_u\mid h_u)]$ 与充要判据（$R^2$ 可测仅是充分条件，附必要性反例）；② 单步 vs 完整目标方向相反的反例（P5a/P5b，含非零失配）；③ 区分 oracle Doob 投影与可实现 Score baseline 子空间（§5.6）；④ TIM + DF1 下联合优化的可实现性仍是开放问题 | **真实但拥挤**：必须靠"精确结构 + 明确边界"立足，不能靠"发现耦合" |

**总判定**：

- "扩大 Score Estimator 函数空间"作为口号 **大部分已被覆盖**；作为**定理**（刚性 + 分解 + 分类）**没有被覆盖**。
- 当前最值得继续审查的候选是 **D1 的类刻画 + D4 的跨 Token 结构**。两者可在同一投影/鞅框架下研究，但其新颖性与可实现增量尚未确认。
- D3 是这个框架的"解释层"，D2 是框架的"边界层"。四者不是四个独立论文，而是**一篇理论论文的四个章节**。

---

## 8. 三个候选创新方案（按理论价值与新颖性排序）

### 方案 A：分数变换的刚性定理与边界分类（"没有免费午餐"理论）

**一句话**：在 TIM 下，若限定逐 Token、奖励无关、前缀可测，并要求对所有允许奖励保持条件协方差 estimand，则分数变换被定理 R 钉死为 $s_t-\bar s_t$。其他推广必须明确说明改变了哪条约束或 estimand。

**核心主张（V1.2，仍待 novelty 审查）**：
1. **Theorem R（刚性）**：在有限动作、softmax $p$、$R$ 有界、$q$ 满支撑（仅坐标变分证明需要）的条件下，DF2（对所有有界 $R$ 保持 $\mathrm{Cov}_q(R,s_t\mid h_t)$）迫使 $T_t=s_t-\bar s_t$。两个独立证明：有界试验函数法（不需要满支撑）与坐标变分法（奖励类取 $u(y_t)$，需要 $q_v>0$）。
2. **Lemma L（分解与秩条件）**：$r=\mathrm{rank}\{s_v\}$；$B=K:=\{T:\sum_vp_vT_v=0\}$ 当且仅当 $r=V-1$；此时每个 $T$ 有分解 $T=Bs+\lambda p$、$\lambda$ 唯一，$B$ 作为矩阵当且仅当 $r=d$ 时唯一（核 $K_0=\{K:Ks_v=0\}$）；$r<V-1$ 时存在 $T\in K\setminus\{Bs\}$（附反例）。DF1 $\Leftrightarrow B\bar s+(p\cdot q)\lambda=0$。
3. **Theorem F′（二因子分解）**：$\mathbb E_q[\psi(s-c)\mid h]=\mathrm{Cov}_q(\psi,s\mid h)+\mathbb E_q[\psi\mid h](\bar s-c)$。$c=\bar s$ 是对全部 $\psi$ 复现分数协方差的唯一中心点；奖励侧基线 $b(h_t)$（哪怕估计的）恰好保持 T2；动作依赖 $\psi$ 一般破坏 DF1。分数侧刚性、奖励侧具有更多变换选择，但只有前缀 baseline 保持原 T2；其他奖励变换通常改变 estimand。
4. **推论 M（乘性/仿射刚性）**：$T=M(h)s_v-c(h)$ 对全部有界 $R$ 满足 DF2 ⇒ $M=I$ 于 $\mathrm{span}\{s_v\}$、$c=\bar s$；乘性方向不提供自由度，$M\neq I$ 属于目标变换。
5. **六个自由度轴**：目标（T1/T2/T3）、奖励侧、测度、逐 token→聚合/加性、偏差预算、估计方式。命题 4b 只排除改变聚合样本估计量的逐点补偿；token 分解仍有 gauge 冗余。
6. **倾斜投影（命题 3′）**：二阶矩最优 $c^\star=\mathbb E_{q_R}[s\mid h]$（$q_R\propto qR^2$）；无约束方差最优 $c_{\mathrm{var}}$ 是**有符号权重**、不是投影；T2 约束下倾斜自由为零。反例：$c^\star$ 可零方差但估计量恒为零；$V=3$ 例子中 $c^\star\neq c_{\mathrm{var}}$（方差差 $4/75$）。

**新颖性状态**：尚未确认。刚性定理本身证明简单；边界分类是否构成增量，需与 06、08 及补充 TIM 文献逐项核查。不得将“目前未在已读文献中找到”写成“首次提出”。

**风险**：审稿人可能说"这是把条件期望的唯一性换了个说法"。反制：类刻画 + 六轴分类 + 每个逃逸方向的具体代价表，三者合起来是文献缺失的"地图"，而非单个恒等式。

**适合**：理论导向的会议（NeurIPS/ICML/ICLR 理论 track，AISTATS，COLT 边缘）。

---

### 方案 B：TIM 下的跨 token 投影理论（完整梯度方差）

**一句话**：SC 让每个 Token 成为鞅差，但不让方差可加；跨项可由奖励平方与后续残差的条件协方差精确表达。若进一步放宽为一般鞅差估计器，可写出 oracle 联合优化问题，但它不是严格 SC 类中的直接优化。

**核心主张（V1.2，仍待 novelty 审查）**：
1. **跨项公式与判据**：$\mathbb E[R^2x_t^\top x_u]=\mathbb E[x_t^\top\mathrm{Cov}_q(R^2,x_u\mid h_u)]$；$R^2$ 的 $h_u$-可测性是跨项消失的**充分**条件，充要判据是该条件协方差期望为零（附必要性反例）。终端奖励下跨项一般非零，但不是结构性必然。
2. **反例**：$T=2$、二值动作、$R=\mathbf 1\{a\neq b\}$；无基线时完整方差为 $0$，单步最优基线把它升到 $1/2$，而单步目标从 $1$ 降到 $1/2$。非零失配版本（$q\neq p$，P5b）方向相同。**单步目标的改进方向与完整方差的方向可以相反。**
3. **Oracle 联合优化问题**：$\min_{x_t\in\mathcal M_t}\mathbb E_q[R^2\|\sum_tx_t\|^2]$ s.t. $E_q[R\sum_tx_t]=\mu$。SC 是可行解，但该类已超出 Score 变换；可实现性、解的存在唯一性和计算方式尚未证明。
4. **加性 CV 的边界（§5.6）**：零均值加性项保持期望；Doob 投影是给定信息集下的 oracle 基准；Score baseline 属于受限的鞅差控制变量类。其可实现最优解仍未建立。
5. **与 OTB/投影修正的精确关系**：01 的精确 $B_t^\star$ 是奖励侧 baseline，其可计算形式依赖结构近似；2610.04766 是相邻的黑盒 CV 工作。本方案若继续发展，必须明确一般鞅差估计器类与严格 Score 变换类的区别，并证明可实现的增量；不能仅诉诸“跨项存在性”或“Doob 分解”。
6. **可计算近似**：用 realized energy/return 作 $R^2$ 的因果代理，给出误差界（开放问题，本轮未做）。

**新颖性状态**：未确认，且与 OTB、TrajCV、2610.04766 的重叠风险较高。只有在可实现估计器和明确理论增量建立后，才能主张新颖性。

**风险**：① 拥挤（01 App. C、09、2610.04766 都在附近）；② 反例是构造性的，经验相关性未知；③ 可计算近似可能才是真正贡献，而它本轮没有做。

**适合**：NeurIPS/ICML 主 track（若有实验）或理论 track（若只有结构结果）。

---

### 方案 C：Score Centering 的统计解剖（投影、plug-in 偏差与 critic 对偶）

**一句话**：SC 是 $L^2(q)$ 投影残差；二阶矩最优中心化是 $L^2(q_R)$ 倾斜投影（方差最优不是概率投影）；plug-in 中心误差通常产生一阶项，cross-fitting 只能控制估计噪声，不能消除系统误差。特定 reward baseline 可以正交化该误差，但不推出普遍的 critic 必要性。

**核心主张（V1.2，仍待 novelty 审查）**：
1. $\Pi_{H_t}s=\bar s_t$，$(I-\Pi)s=s-\bar s$——SC 的几何身份。
2. 二阶矩最优 = $L^2(q_R)$ 投影；无约束方差最优是**有符号权重**、不是投影；T2 约束下唯一解 $c=\bar s$（命题 3′）。
3. plug-in 偏差 $=-\mathbb E_q[\mathbb E_q[R\mid h]\,\delta\mid h]$，精确、一阶（无高阶项）；cross-fitting 只消除条件零均值的估计噪声，**不消除系统误差**（命题 5，V1.1）。
4. critic baseline 可在特定构造中消除中心估计误差的一阶项；这不证明所有正交化都必须使用 critic，也不证明该 critic 是完整梯度方差最优。

**新颖性**：零件全部已知（投影、plug-in、半参数正交性）；组装方式是新的，但接近"半参数统计的常识"。**这是三个方案里最弱的一个**，更适合作为方案 A/B 的一节，或一篇 workshop paper。

**风险**：被审稿人视为"用统计语言重述已知事实"。

---

### 排序与合并建议

| 排名 | 方案 | 理论价值 | 新颖性 | 风险 | 建议 |
|---|---|---|---|---|---|
| 1 | A（刚性 + 分类） | 理论边界清晰 | 未确认 | 中高（定理可能过于直接，近邻工作尚待审查） | **作为理论基线，不先承诺论文骨架** |
| 2 | B（跨 Token 结构） | 理论潜力高 | 未确认 | 高（OTB / TrajCV / CV 文献拥挤，可实现算法未定义） | **先完成可实现性与文献审查** |
| 3 | C（统计解剖） | 中 | 低中 | 中 | 降为 A/B 的一节或 workshop |

**暂定叙事（非投稿承诺）**：若 A/B 均通过新颖性和可实现性审查，可考虑整合为一篇论文；标题暂定 *"What Can a Score Estimator Do? Rigidity and the Cross-Token Frontier under Training–Inference Mismatch"*：
- §2–§3：A 的刚性定理 + 分类（负结果，建立"哪里没有自由"）；
- §4：C 的投影解剖（解释为什么 SC 是自然的、以及它的统计脆弱性）；
- §5–§6：B 的跨 Token 恒等式 + 反例 + 一般鞅差 oracle 问题（是否能形成正面结果尚待验证）；
- §7：与 OTB / 2610.04766 / SeqSC 的精确边界；
- §8：开放问题（可计算近似、T1–T2 组合、停止）。

这样"负结果 + 正结果 + 解释"三件套齐全，避免了纯 no-go 论文的单调感。

---

## 9. 严格自我反驳

### 9.1 对方案 A 的反驳

**反驳 1（最致命）**："Theorem R 是条件期望唯一性的坐标化，两行证明，算不上一篇论文的贡献。"

诚实评估：**部分成立**。定理本身确实平凡。可辩护的部分只有三点：(i) 类的定义是精确的（奖励无关、逐 token、前缀可测、对所有有界 $R$）；(ii) 文献中没有人写过这个类；(iii) 分类（六轴 + 五类塌缩 + 代价表）是新的组织方式。如果审稿人坚持"平凡"，方案 A 单独无法存活——这正是必须与 B 合并的原因。

**反驳 2**："你把类定义得正好让定理成立（'对所有 $R$' 太强），这是循环论证。"

回应：类定义来自原始 SC 的主张本身——04 的 SC 就是奖励无关、逐 token、对任意奖励成立的。定理说的是"在该主张自己的公理内无法再推广"。放松"对所有 $R$"正是倾斜投影（命题 3′），我们给出了它的精确解与反例；放松"逐 token"正是跨 token（方案 B）；放松"奖励无关"正是 baseline（已被 03/06/01 覆盖）。所以不是循环，而是**穷举**。但审稿人仍可能不满，需在写作时把"类来自原文主张"这一点用 04 的原文锚定。

**反驳 3**："温度、top-k、分数误设下定理不成立，你的'刚性'是脆弱的。"

回应：定理的条件是"$s$ 是真实的 $\nabla\log p$"。若分数被误设（温度错、top-k 截断），刚性的对象变成误设分数的协方差，"修正"是另一个问题（04 §4.1 的 top-k 已触及）。这应作为定理的边界明确写出，而不是隐藏。它甚至可能是一个扩展点：**误设分数下的最优中心化**。

### 9.2 对方案 B 的反驳

**反驳 1（最致命）**："这就是 OTB（01）的 App. C，换了个名字。"

诚实评估：**部分成立，V1.1 使它更尖锐**。01 App. C 已经给出含跨 token 项的精确 $B_t^\star$，并用两个近似把它变成单步形式；而 §5.6 只把一般 Doob oracle 投影与可实现 Score baseline 子空间区分开来，尚未建立二者等价。V1.2 之后，方案 B 只能谨慎表述为：在严格 SC 类中，跨 Token 协方差有精确条件表达式；若放宽到一般鞅差估计器，则得到一个 oracle 联合二次优化问题。它是否产生可实现算法、是否超出 OTB/TrajCV/控制变量文献，尚未确定。注意 V1.0 曾声称"鞅正交二分给出 01 近似条件之外的精确充要条件"，V1.1 已修正：$R^2$ 可测只是充分条件，充要判据是条件协方差为零——所以不能再用"精确 vs 近似"来划界，必须用"约束联合优化 vs 奖励侧逐项 CV"。这三点是否足够支撑"新理论"，**仍存疑**；写作时必须逐条对照 01 的 Eq. (29)–(34) 与 §5.6，不能含糊。

**反驳 2**："反例是构造性的、测度为零的巧合，说明不了单步优化通常有害。"

诚实评估：**成立**。反例只证明"单步目标与完整目标的方向可以相反"这一逻辑命题，不证明"通常相反"。真实 LLM 训练中跨项有多大，是经验问题，本轮无法回答。写作时必须把反例定位为"逻辑反例"而非"经验证据"，否则是过度声称。

**反驳 3**："$R^2$ 的因果代理不可计算，你的'可计算近似'是空头支票。"

诚实评估：**成立**。$\mathrm{Cov}_q(R^2,x_u\mid h_u)$ 需要未来奖励的二阶统计；用 realized return 代理会有偏差。本轮没有给出近似方案，这是方案 B 最大的未完成部分。如果 Human 决定推进 B，**下一步必须是近似方案的设计与误差界**，否则 B 只有结构没有算法。

**反驳 4**："2610.04766 已经证明逐动作最优 ≠ 整体最优，你的'二分'只是它的特例。"

回应：2610.04766 是黑盒无偏 CV 设定，未在当前证据中看到 TIM 与 DF1 约束；其逐动作分解与本项目跨 Token 鞅差结构可能不同，但必须全文逐式核对后才能确认差异。但审稿人可能不买账，需在 Related Work 中用一段精确区分。

### 9.3 对方案 C 的反驳

**反驳 1**："投影、plug-in 偏差、正交性都是半参数统计的标准工具，你只是换了个场景。"

诚实评估：方案 C 的新颖性最低。当前只证明了特定 plug-in 构造下 reward baseline 可消除中心估计误差的一阶项；尚未证明“稳健中心化必然需要 critic”。**不建议单独成文。**

### 9.4 对项目整体的反驳（最重要）

**反驳 1**："整个项目是'为什么你不能做得更好'的理论，负面结果为主，正面结果（跨 token）又拥挤且无实验。"

诚实评估：**这是最大的项目级风险**。P0–P5 的精确枚举只能验证数学例子，不会证明跨 Token 项在真实 LLM 中显著，也不会证明方案 B 新颖。需要先得到可实现的估计器，再决定是否进入 LLM 预实验。

**反驳 2**："你们所有理论都是关于 T2（协方差估计量），而 T2 $\neq$ T1。优化一个错的目的一半，意义何在？"

诚实评估：**这是最深刻的批评**。我们的回答：SC 的实际目标就是 T2（04 明确承认），T1–T2 的差距是测度修正问题（IS/TIS），两者可组合（04 §A.2、08）。但一个完整的理论最终必须处理组合——本轮刻意没有展开 T1–T2 的测度轴，这是范围限制；若该差距主导训练效果，需重新评估研究问题。**如果 Human 认为 T1–T2 组合才是核心，本项目的重心需要调整。**

**反驳 3**："TIM 校正与奖励侧 CV（DLC、GRACE、ABC）可能已经包含了你们的部分结论，而你们只读了摘要。"

诚实评估：**成立，且无法在本轮消除**。这三篇（两篇 TIM 校正 + 一篇奖励侧 CV）只读了摘要，按 0.1 的规则不用于 novelty 判断。**在正式写作前必须精读这三篇**，否则存在撞车风险。这是 TASK-010（GPT 文献复核）的首要任务。

**反驳 4**："有没有更简单的替代解释——SC 的全部价值就是'减去一个基线'，你们的理论只是把 baseline 理论翻译了一遍？"

回应：**这是必须正面回答的"最简解释"**。SC 与 baseline 的关系：baseline 减在奖励侧（$R-b$），SC 减在分数侧（$s-\bar s$）；定理 F′（F2）说明分数侧的中心点被钉死、奖励侧只以 $\mathrm{Cov}(\psi,s)$ 进入估计量——两者**可分离**，但在估计量层面**不完全等价**（baseline 保持 T2，SC 也保持 T2，但二者对 $c$ 的敏感性完全不同；且 SC 有 $p$ 方向坐标）。如果这个"可分离性"最终被证明只是记号上的，方案 A 的价值会大幅缩水。**这是最需要 GPT 独立审稿人攻击的点。**

**反驳 5（来自 06 Prop. 5 的精确撞车，比反驳 4 更尖锐）**："06 已经证明样本协方差估计中中心化奖励侧或分数侧可得到同一估计量：Eq. (17) 中 $\frac{1}{n-1}\sum_i(X_i-\bar X)(Y_i-\beta)=\frac{1}{n-1}\sum_i(X_i-\alpha)(Y_i-\bar Y)=\hat\sigma_1$，且两者都做无额外效果。你们的'分数侧刚性、奖励侧自由'只是这个恒等式的重述。"

诚实评估：**这是本轮发现的最尖锐的撞车**。06 Prop. 5 的样本协方差恒等式已覆盖“中心化奖励或分数可得到相同样本估计量”。F′ 的总体条件恒等式与动作依赖变换边界，是否构成有意义增量仍未确定；引理 L 和推论 M 也必须与已知 softmax 线性代数性质比较。如果审稿人认为这些是"技术性推广"，方案 A 的贡献将退化为分类表。**必须在写作前与 GPT 逐条核对 06 的 Prop. 5–15，确认增量；这也可能意味着论文的正确重心是"估计量目标 + 加性 CV/跨 token 自由度"，而把刚性定理降为引理。**

**反驳 6（V1.1 自审：上一版有实质性数学错误）**："V1.0 用逐 token 唯一性'推出'聚合唯一、把逐 token 补偿当作自由度、把 $R^2$ 倾斜均值称为'方差最优'、把 $R^2$ 可测性写成充要条件、把 cross-fitting 一概判为无效——这些都不是小瑕疵，而是错误。一个连基本推导都出错的框架，凭什么可信？"

诚实评估：**这一反驳比前五个更根本，而且成立**。V1.1 逐条修正后，必须面对两个后果：(i) 修正的方向是"结论更精确、可行空间更受约束"——对所有奖励保持聚合 estimand 时总和被钉死（token 分解仍有 gauge 冗余）；仿射乘性变换在 DF2 下受推论 M 约束；二阶矩最优不是方差最优（命题 3′）——这意味着"扩展 Score Estimator 函数空间"的正面空间比 V1.0 声称的还要小；(ii) 框架的价值因此更依赖**审计与分类的准确性**，而分类的准确性恰恰刚被证伪过一次。应对方式：(a) 每个命题给出完整假设、证明与边界（本轮已做）；(b) EXP-001（P1–P5）用精确枚举把每个关键命题变成可核对的数值事实，协议见 `experiments/EXP-001/spec.md`（DRAFT，未冻结）；(c) 在论文中把 V1.0 式的过度陈述列为"常见错误清单"——如果我们的错误是文献中普遍存在的，这份清单本身就是贡献的一部分。**但若 GPT 复核再发现同级别错误，本框架应被降级为技术报告，而不是论文。**"

---

## 10. 给 Human 的决策点（V1.2）

### 决策 1：是否批准 EXP-001

- 范围仅为 CPU 精确枚举 P0–P5。
- 不涉及模型训练、GPU 或真实 LLM 经验结论。
- Human 批准后，GPT 完成 Protocol Freeze；Codex 才可实现。

### 决策 2：研究方向

四个切入点继续保留，但当前没有足够证据确认方案 A 或 B 已构成可发表创新。预实验只检查数学正确性，不替 Human 决定研究方向。

### 决策 3：后续文献

DLC、GRACE、ABC 仍需全文审查；在完成前，相关 novelty 判断保持未决。

### 决策 4：LLM 训练预实验

本轮不批准。必须先完成 EXP-001、GPT Result Audit，并提出可实现的候选估计器与公平 Baseline。

### 决策 5：T1–T2 边界

当前研究明确以 T2 为分析对象。T1–T2 测度修正组合不在 EXP-001 范围内，后续由 Human 决定是否单独立项。

## 11. V1.1 修订记录（对照本轮数学审查意见）

> 说明：本节仅记录 V1.1 当时的历史修订，不代表这些表述全部仍是当前结论。V1.1 中关于聚合自由度、Doob 投影与 Score baseline 的部分判断已在 V1.2 更正；当前结论以正文和 §12 为准。

| # | 审查意见指出的问题 | V1.1 修正 | 位置 | 对应预实验 |
|---|---|---|---|---|
| 1 | 用逐 token 唯一性直接推出聚合唯一（原 Proposition 4） | 命题 4 重写：4a 逐 token（定理 R）；4b 聚合 DF2 对全部有界 $R$ 直接证明总和逐点钉死；4c 规范冗余；4d 受限奖励类的核。逐 token 唯一是**更强公理**，不是聚合唯一的证明 | §3.1 | P1 |
| 2 | 把逐 token 补偿当作自由度（原"跨 token 补偿"轴） | 轴 3 重定义：聚合样本估计量无变化；严格 SC 的中心化项唯一；另行讨论一般零均值加性 CV 与 oracle Doob 投影；§5.3 与 §5.6 重写 | §3.3, §5.3, §5.6 | — |
| 3 | 称 $c^\star=\mathbb E[R^2s]/\mathbb E[R^2]$ 为"方差最优" | 命题 3′ 三分：二阶矩最优 / 无约束方差最优（有符号权重，非投影）/ T2 约束最优；$V=3$ 精确反例 | §2.5, §4.2, §4.6 | P3 |
| 4 | "跨项消失 ⇔ $R^2$ 前缀可测"不成立 | 改为充分条件 + 充要判据（条件协方差期望为零）+ 必要性反例；删除"终端奖励必然有跨项" | §5.1, 方案 B 主张 1 | P4 |
| 5 | 矩阵分解唯一性含糊，$KS=0$ 导致 $B$ 不唯一 | 引理 L 重写：$r=\mathrm{rank}\{s_v\}$；$B=K$ 当且仅当 $r=V-1$；$\lambda$ 唯一；$B$ 唯一当且仅当 $r=d$；核 $K_0$；降秩反例。新增推论 M（乘性/仿射刚性，回应用户"乘性中心化方向"的指示） | §2.4 | P2 |
| 6 | 定理 F 隐含 $x=s-\bar s$；$\mathrm{Cov}(\psi,s)$ 与 $\mathbb E[\psi x]$ 未区分 | 定理 F′ (F1)–(F4)：一般中心点恒等式；$c=\bar s$ 对全部 $\psi$ 的必要性；奖励侧自由（含估计 baseline）；动作依赖 $\psi$ 破坏 DF1 | §3.2, §9.4 反驳 4 | P1 |
| 7 | 定理 R 假设不全（满支撑、奖励类、可测性） | (A1)–(A3) 显式化；两个独立证明（有界试验函数法不需满支撑；坐标变分法需 $q_v>0$）；六条边界 | §2.3 | P1 |
| 8 | "cross-fitting 无效"过宽 | 命题 5 精确化：精确一阶偏差；cross-fitting 只消除条件零均值的估计噪声，不消除系统误差 | §4.3, §4.5, §4.6 | — |
| 9 | T3 未区分条件权重 / token ratio / 轨迹 ratio | §1.5 引理 T3（混合测度）+ 六权重表 + 精确 IS 两条推论；与 04 §A.2、08 Prop. 2(g) 的调和列为 GPT 复核项 | §1.2, §1.5 | — |
| 10 | 其余不严谨表述（六轴、Cross-fitting、Critic 等） | 六轴重编号（0–5）；命题 6 精确化；全文各节标注 V1.1 修正点 | 全文 | — |

**P0（GPT 反例）**：已从当前对话中恢复原始两 Token Bernoulli 反例，并在 `experiments/EXP-001/spec.md` 中补全精确输入与解析值。P5b 是另一个非零失配反例，二者分别保留。

**当前状态**：V1.2 已完成 GPT 独立数学审查并形成修订；EXP-001 尚未获得 Human 批准，尚未 Protocol Freeze，尚未运行。P0–P5 执行后仍需 GPT Result Audit。


## 12. V1.2 GPT 独立审查修订记录

| 位置 | V1.1 问题 | V1.2 修正 |
|---|---|---|
| §1.5 | 混合测度公式仅覆盖 $E_qW=1$，容易被误用于 clipped TIS | 加入 $Z=E_qW$ 归一化因子，单列 clipped weight 的边界 |
| §2.3 | 一般证明把向量 $D$ 当作标量奖励使用 | 改为逐坐标有界试验函数；明确奖励类必须允许动作变化 |
| §3.1 | 聚合命题证明错误地假设其他 token 项已由逐 token 定理消去 | 改为直接由 $E[R\sum_t\Delta_t]=0$ 对所有有界 $R$ 推出总和 $\sum_t\Delta_t=0$；保留 token gauge 非唯一性 |
| §3.2 | F3(i) 错称任意 baseline 使 $E[R-b\mid h]=0$；F3(iii) 对动作依赖的条件过强 | 改为利用 $E[x\mid h]=0$；动作依赖时 DF1 的准确条件为条件协方差为零 |
| §3.4 | 动作依赖乘法/归一化被误称为自动保持 DF1 | 明确未经重新中心化通常破坏 DF1；重新中心化后改变 estimand |
| §4.4 | 过早断言“不是非参数统计问题” | 改为依赖 $q$ 的观测模型；人口投影与有限样本估计分开 |
| §5.3 | 将任意鞅差估计器优化与严格 Score Centering 混为一谈 | 分为严格 SC 类与一般 martingale-difference estimator 类；后者标为 oracle/开放问题 |
| §5.6 | Doob 投影、Score baseline 与 critic 被错误等同 | 区分 oracle 投影、可实现的 score-baseline 子空间与 critic 正交化 |
| §5.2 / EXP-001 P5 | P5a 逐点值排列错误；P5b 单步目标系数与最优 baseline 错误 | P5a 改为 $(-2B,0,0,2B)$；P5b 单步目标改为 $0.2436-0.4872B+0.42B^2$，最优 $B=0.58$ |
| §6 / matrix | 06 被误标为“无 TIM” | 更正为 TIM / policy staleness motivated covariance analysis |

**审查结论**：V1.1 存在实质性错误，不能直接用于预实验。V1.2 已修正上述可定位问题；仍未证明的是一般鞅差类的可实现最优解与新颖性。EXP-001 仅验证明确列出的有限维恒等式和反例，不验证论文新颖性，也不验证真实 LLM 训练收益。

---

## 附：本文件主张的分层索引

| 编号 | 主张 | 类型 | 位置 |
|---|---|---|---|
| Prop. 1 | 前缀可测加性中心化逐点唯一 | 【推导】（平凡） | §2.2 |
| DF1/DF2 | 零均值 vs 估计量保持 | 【推导】（定义） | §2.3 |
| 定理 R | 刚性：DF2（全部有界 $R$）⇒ $T=s-\bar s$；两个证明与边界 | 【推导】 | §2.3 |
| 引理 L | 秩条件与 $T=Bs+\lambda p$ 分解：$B=K$ 当且仅当 $r=V-1$；$B$ 唯一当且仅当 $r=d$ | 【推导】 | §2.4 |
| 推论 M | 乘性/仿射中心化刚性：$M=I$ 于 $\mathrm{span}\{s\}$，$c=\bar s$ | 【推导】 | §2.4 |
| 命题 3′ | 二阶矩最优（$q_R$ 倾斜）≠ 无约束方差最优（有符号权重）≠ T2 约束最优；反例 | 【推导】+【反例】 | §2.5 |
| 定理 F′ | 二因子分解：$\mathrm{Cov}(\psi,s)$ 免中心化，$\mathbb E[\psi x]$ 不是；$c=\bar s$ 唯一；奖励侧自由、分数侧钉死 | 【推导】 | §3.2 |
| 命题 4 | 逐 token 保持推出 SC；聚合保持只钉死总和，token 分解仍有 gauge 非唯一性 | 【推导】 | §3.1 |
| 六轴表 | 真实自由度的清单（0–5） | 【推导】+【假设】 | §3.3 |
| 五类塌缩 | 表面推广的偏差公式 | 【推导】 | §3.4 |
| 引理 T3 | 混合测度公式；条件权重/token ratio/轨迹 ratio 统一；精确 IS 两条推论 | 【推导】 | §1.5 |
| 投影解剖 | SC = $L^2(q)$ 投影残差；二阶矩最优 = $L^2(q_R)$；方差最优不是投影 | 【推导】（零件【已有】） | §4.1–4.2 |
| 命题 5 | plug-in 偏差精确一阶；cross-fitting 只救噪声、不救系统误差 | 【推导】 | §4.3 |
| 命题 6 | critic 可在特定中心估计误差项中实现正交化；不等于完整方差最优 Doob CV | 【推导】 | §4.3 |
| 跨项公式 | $\mathbb E[R^2x_t^\top x_u]=\mathbb E[x_t^\top\mathrm{Cov}_q(R^2,x_u\mid h_u)]$ | 【推导】 | §5.1 |
| 跨项判据 | $R^2$ 前缀可测仅是充分条件；充要判据 = 条件协方差期望为零（含必要性反例） | 【推导】+【反例】 | §5.1 |
| 反例（D4） | 单步目标下降、完整方差上升（P5a on-policy；P5b $q\neq p$） | 【反例】 | §5.2 |
| 加性 CV / Doob | 零均值加性项保持目标；给定信息集的 Doob 投影是 oracle 基准；Score baseline 是受限鞅差控制变量族 | 【推导】（标准事实，边界已修正） | §5.6 |
| 预实验协议 | P1–P5 精确枚举；精确输入、解析结果、通过标准 | 协议（DRAFT，未冻结） | `experiments/EXP-001/spec.md` |
| 文献结论 | 各工作的原文结果 | 【已有】（附位置） | §1.3、§6 |
| 新颖性判断 | "未被系统处理"等 | 【假设】（待 GPT 复核） | §0.3、§7 |

> 说明：所有【推导】均未经独立审稿，可能包含错误（V1.0 即包含若干实质性错误，见 §11）；所有【假设】均需要在写作前由 GPT 独立核查。本文件与 EXP-001 协议均不包含任何实验结果。

