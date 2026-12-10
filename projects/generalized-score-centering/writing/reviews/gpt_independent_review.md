# GPT Independent Review — Generalized Score Centering V1.1 / EXP-001

**日期**：2026-12-10  
**审查对象**：`idea.md` V1.1、`research_proposal.md` V1、`experiments/EXP-001/spec.md` v0.1、文献矩阵与证据笔记。  
**结论**：V1.1 存在实质性数学与数值错误，不可原样进入预实验。相关问题已在 `idea.md` V1.2、`research_proposal.md` V2.0 和 EXP-001 v0.2 中修正。

## 1. 主要发现

| 严重度 | 位置 | 问题 | 修正 |
|---|---|---|---|
| Critical | idea §3.1 Proposition 4b | 用逐 Token 定理证明聚合唯一，逻辑不成立；聚合约束只钉死总和 | 直接由对所有有界奖励的聚合等式推出 $\sum_t\Delta_t=0$ a.s.；保留 token gauge 非唯一性 |
| Critical | idea §5.6 | 把 Doob 投影、$b(h_t)x_t$ Score baseline 和 critic 等同；声称的条件期望等式不成立 | 区分 oracle Doob 投影与受限 martingale-difference CV；删除错误等同 |
| High | idea §3.2 F3 | 任意 baseline 不会令 $E[R-b\mid h]=0$ | 改为利用 $E[x\mid h]=0$ 证明 T2 保持 |
| High | idea §3.2 F3(iii) | 动作依赖变换的 DF1 条件写得过强 | 正确条件为 $\operatorname{Cov}_q(\psi(c,h,a),s\mid h)=0$ |
| High | idea §3.4 | 动作依赖乘法/归一化被说成自动保持 DF1 | 未重新中心化时一般破坏 DF1；重新中心化后改变 estimand |
| High | idea §1.5 | 混合测度公式没有覆盖未归一化 clipped weights | 加入 $Z=E_q[W]$ 与归一化测度 $H$ |
| High | EXP P5b | 单步目标多项式错误，最优 baseline 错误 | 正确为 $0.2436-0.4872B+0.42B^2$，$B_{step}=0.58$ |
| Medium | EXP P5a | 逐点估计量值的顺序错误 | 改为 $(-2B,0,0,2B)$ |
| Medium | idea §4 | 过早断言“不是非参数统计问题” | 改为由 $q$ 的 observation model 决定 |
| Medium | matrix row 06 | 将 Han & Hu 误标为无 TIM | 更正为 TIM / policy-staleness motivated covariance analysis |

## 2. 已独立核算的数值

### P0：此前 GPT 给出的 Bernoulli 反例

$q(1)=0.5$，$p(1)=0.7$，$x(a)=a-0.5$，Reward 表为 $R(1,1)=2$、混合动作奖励为 10、$R(0,0)=0$。精确枚举得到：

- $E[G_B]=1/2$，与 $B$ 无关。
- $B=0$ 时完整方差 $3/4$，局部目标 $51/2$。
- $B=11/2$ 时完整方差 $83/8$，局部目标 $83/8$。

因此局部目标下降而完整方差上升。

### P5a：On-policy XOR

按轨迹 $(++,+-,-+,--)$，$G_B=(-2B,0,0,2B)$；单步目标最优 $B=1/2$，完整方差最优 $B=0$。

### P5b：非零 TIM Bernoulli

$q(1)=0.7$，$p(1)=0.3$，$x(1)=0.3$，$x(0)=-0.7$，$R=1[a\ne b]$。精确枚举得到：

- $E[G_B]=-0.168$；
- 完整方差 $0.42B^2-0.1344B+0.038976$，最优 $B=0.16$；
- 单步目标 $0.2436-0.4872B+0.42B^2$，最优 $B=0.58$。

因此 $B:0\to0.58$ 使单步目标下降 $0.2436\to0.102312$，但完整方差上升 $0.038976\to0.102312$。

## 2.1 P0–P5 解析值交叉核算

以下是 GPT 在生成修订包前进行的解析算术核对，不是 EXP-001 运行结果。

| 测试 | 精确核对结果 |
|---|---|
| P0 | $E[G_B]=1/2$；$B=0$ 时局部目标 $51/2$、完整方差 $3/4$；$B=11/2$ 时二者均为 $83/8$ |
| P1 | $p=(1/2,1/3,1/6)$、$q=(1/5,3/10,1/2)$；$\bar s=q-p$，解 $T_v=e_v-q$ |
| P2 | Part A $p^TS=0$、rank $S=2$、$\dim K=\dim\{BS\}=8$、$\dim K_0=8$；Part B 的 $T=(0,1,-1)$ 属于 $K$ 但不属于 $\{Bs\}$ |
| P3 | $c^*=(4/5,1/5)$；$c_{var}=(1,0)$；$S(c^*)=8/15$；方差差 $4/75$ |
| P4a | 跨项 $-1/2$；对角项和 $1$；完整二阶矩 $0$ |
| P5a | $L(0)=1$、$L(1/2)=1/2$；完整方差 $0\to1/2$ |
| P5b | $L(B)=0.2436-0.4872B+0.42B^2$，$B_{step}=0.58$；完整方差最优 $B_{full}=0.16$；$B=0\to0.58$ 时方差 $0.038976\to0.102312$ |

P4b/P4c 的条件可测性结论按 spec 中给定构造成立；正式执行时仍需逐项由精确枚举输出确认。

## 3. 理论结论的当前边界

1. Theorem R 在“奖励无关、逐 Token、对所有允许的有界动作奖励保持条件协方差 estimand”下成立；它不是对任意 reward class 或任意 sequence estimator 的普遍唯一性。
2. 聚合 estimand 保持只推出总和与 SC 总和 q-a.s. 相同；Token 分解仍可 gauge 非唯一，但不改变聚合样本估计量。
3. Lemma L 的秩/维数结论在其矩阵定义下成立；$B$ 矩阵不唯一与 $BS$ 分量唯一必须区分。
4. 一般鞅差估计器优化不是严格 Score Centering 的简单扩展。其可实现性、计算性和与 OTB 的区别仍未解决。
5. Doob 投影是 oracle 基准，不是当前可执行的 Score baseline 算法。
6. P0–P5 通过只能确认有限维公式，不能证明真实 LLM 中跨 Token 项显著，也不能证明新颖性。

## 4. 文献审查发现

- Han & Hu (arXiv:2610.22263) 的摘要与背景明确将 TIM / policy staleness 作为研究动机，原矩阵“无 TIM”分类错误。
- DLC、GRACE、ABC 仍为摘要级证据；不能据此做 novelty 排除或确认。
- OTB 的精确跨 Token baseline、TrajCV、2610.04766 是方案 B 的直接近邻。必须在正式研究主张前逐式对照。

## 5. 执行建议

**建议批准的范围**：仅 EXP-001 v0.2 的 CPU 精确枚举，Human 批准后 Protocol Freeze。P0–P5 的解析值已由 GPT 独立核算；尚未执行枚举。  
**不建议批准**：任何 1–3B LLM 训练预实验。当前尚无可实现的跨 Token 新算法，数学枚举也不验证实际训练效果。

## 6. 剩余风险

- V1.2 的修正仍需在执行后由原始精确结果复核。
- 方案 A 的新颖性风险高：Theorem R 证明简单，需避免把分类表包装成强理论创新。
- 方案 B 的新颖性风险中高：OTB App. C 与 control-variate 文献已覆盖相邻结构。
- T1–T2 的 estimand gap 仍然存在，当前 EXP 不解决它。
