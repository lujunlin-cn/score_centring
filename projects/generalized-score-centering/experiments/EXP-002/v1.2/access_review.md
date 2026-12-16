# 已知均匀代理时，抽样与点名查询的独立数学审查

2026-12-16 · TASK-044 · Codex 独立反例审查

本稿核查路线一的局部概率访问问题。目标与 [固定日志的访问模型](query_math_review.md) 一致，在给定剩余质量及已知项后估计一个节点的未知条件均值。以下为独立推导，模型训练和文献首创性另需证据。

**审查结论为通过，须保留硬预算、精确概率和大支持条件。** 两个候选风险阶均成立。低质量动作构造要按首次发现的不同低质量编号截停。两个下界可以各用同一个先验同时处理允许偏差和统一无偏的情形。上界可用一条同时利用全部回传的估计式达到。

## 1. 量词与风险

令 $r_i=1/(2d)$，$s_i$ 为已知向量，$\|s_i\|\le1$。未知 $q_i>0$，$\sum_iq_i=1$，$\mathrm{TV}(q,r)=\sum_i|q_i-r_i|/2\le\varepsilon$。假定

$$
0<\varepsilon\le 1/8,\quad n\ge1,\quad k\ge0,\quad
d\ge128\max\{n,k,1/\varepsilon\},
$$

其中 $d,n,k$ 为整数。令 $\mu_q=\sum_i q_i s_i$。策略知道 $r,s,\varepsilon,n,k$，可随机化、自适应交错两种调用并提前停止。

- PR 每次独立抽 $I\sim q$ 并返回 $(I,q_I)$，至多 $n$ 次。
- EVAL 每次指定一个编号 $i$ 并精确取得 $q_i$，至多 $k$ 次。重复查询计费。

预算逐次实现都受限。算法只读上述输入，分数表可独立于 $q$ 固定，所有候选 $q$ 在抽样前选定。损失为平方欧氏误差。记 $R$ 为策略取下确界、其后对允许的 $s,q$ 取上确界的风险，$R_{\rm ub}$ 另要求对每张表和每个允许的 $q$ 无偏。定义

$$
U_-=\frac1{n+k/\varepsilon},\qquad
U_+=\frac{\varepsilon^2}{n\varepsilon+k/d}.
$$

则有

$$
\boxed{
R_{\rm ub}\asymp U_-+U_+,\qquad
R\asymp\min\{\varepsilon^2,U_-+U_+\}.
}
\tag{1}
$$

这里的常数与 $n,k,d,\varepsilon$ 和分数维度无关。$U_-$ 对应低质量动作，$U_+$ 对应少数动作上增加的质量。等价地，约定除零为 $+\infty$，

$$
R_{\rm ub}\asymp\min\!\left\{\frac1n,
        \frac{\varepsilon}{\min(n,k)},\frac{d\varepsilon^2}k\right\},
\quad
R\asymp\min\!\left\{\varepsilon^2,\frac1n,
        \frac{\varepsilon}{\min(n,k)}\right\}.
\tag{2}
$$

为核对化简，令 $x=1/n,y=\varepsilon/k,z=\varepsilon/n,t=d\varepsilon^2/k$。因 $z\le x,y\le t$，有
$\max\{\min(x,y),\min(z,t)\}=\min\{x,\max(y,z),t\}$。而 $k\le d/128$ 使 $t\ge128\varepsilon^2$。这同时覆盖 $k=0$。

两族下界共用同一张表，前 $d$ 项为 $+1$，后 $d$ 项为 $-1$。因此即使只允许这个固定标量表，下界仍成立。该表对均匀 learner 可以用 $\log r_i+\theta s_i$ 的 logit 在 $\theta=0$ 处实现。常量分数表的风险恒为零，不能把这一下界逐表套用。

## 2. 一条无偏估计式即可达到上界

独立取得 $n$ 个 PR 编号，再从 $r$ 有放回独立抽 $k$ 个编号作点名。令 $\mathcal J$ 为这 $n+k$ 个记录的多重集。取

$$
\gamma=\frac{k}{k+n\varepsilon},\qquad
\widehat\mu=\gamma\mu_r+
\sum_{i\in\mathcal J}
\frac{q_i-\gamma r_i}{nq_i+kr_i}s_i .
\tag{3}
$$

每项只用该次可见的概率。保留重复项的重数。因编号 $i$ 的预期出现次数为 $nq_i+kr_i$，有 $E\widehat\mu=\mu_q$。独立求和并以二阶矩界方差，得

$$
E\|\widehat\mu-\mu_q\|^2\le
 \sum_i\frac{(q_i-\gamma r_i)^2}{nq_i+kr_i}
 \le \frac{2(1-\gamma)^2}{n}
     +2\gamma^2\sum_i\frac{(q_i-r_i)^2}{nq_i+kr_i}.
$$

当 $k>0$ 时，$q_i<r_i$ 的项之和至多为 $\varepsilon/k$，因为 $r_i-q_i\le r_i$ 且总负差为 $\mathrm{TV}(q,r)$。正差同理至多为 $\varepsilon/n$，另由 $\sum_{q_i>r_i}(q_i-r_i)^2\le\varepsilon^2$ 得上界 $2d\varepsilon^2/k$。于是

$$
\frac{(1-\gamma)^2}{n}+\gamma^2\frac{\varepsilon}{k}=U_-,
\quad
\min(\varepsilon/n,2d\varepsilon^2/k)\le3U_+,
\quad
E\|\widehat\mu-\mu_q\|^2\le2U_-+6U_+.
$$

$k=0$ 时式 (3) 正好是 PR 样本均值，风险至多 $1/n$。允许偏差时，还可直接输出 $\mu_r$，由 $\|\mu_q-\mu_r\|\le2\varepsilon$ 得风险至多 $4\varepsilon^2$。按已知参数选择较小的上界即可。

## 3. 低质量动作的下界

### 3.1 先验与判别量

取 $\theta=\pm1$ 等概率，令

$$
\delta^2=\min(\varepsilon^2,1/n,\varepsilon/k),\qquad
m=\lfloor d\varepsilon\rfloor,\quad h=\lfloor d\delta/128\rfloor,\quad
\eta=\frac{\varepsilon}{64(n+1)} .
$$

在每一分数符号 $s=\pm1$ 的 $d$ 个编号中，独立均匀选出 $m-s\theta h$ 个低质量编号。低、高两类的单项概率分别为

$$
q_\ell=\frac{\eta}{2d},\qquad q_H=\frac{1-\eta m/d}{2(d-m)} .
$$

两世界的概率值相同，区别在编号归属。$m\ge128$，$d\delta\ge128$，故 $h\ge d\delta/256\ge1/2$ 且 $h$ 为正整数，$127h\le m$。分布严格为正，总质量为 1，$\mathrm{TV}=m(1-\eta)/d\le\varepsilon$。每个实现的目标恰为

$$
\mu_q=\theta a,\qquad a=2h(q_H-q_\ell)=\frac{h(1-\eta)}{d-m}\ge\delta/512 .
$$

先固定算法种子或将其纳入交互记录 $\mathcal D$。记两条件日志律为 $P_\pm$，等权混合下的判别量为

$$
D=E\{E[\theta\mid\mathcal D]^2\}
 =\frac12\int\frac{(dP_+-dP_-)^2}{dP_++dP_-}.
$$

被积式按任意共同支配测度理解。允许偏差时，最小先验风险为 $a^2(1-D)$。若 $T$ 对每个参数无偏，则 $E[T\theta]=a$，故 $ET^2\ge a^2/D$，先验风险至少 $a^2(1-D)/D$。这只对估计器在原始实验中的无偏性提出要求，后续截停仅用于控制原日志的 $D$。

### 3.2 自适应日志的判别量上界

先提供全部 $n$ 个独立 PR 结果，再允许 $k$ 次自适应点名。这一加强实验可模拟任何交错调用，且条件期望的平方平均只会因额外信息而增加。至少一次 PR 命中低质量的概率至多 $n\eta\varepsilon$，其对 $D$ 的贡献不超过此概率。选取所有 PR 均为高质量的分支时，该事件的概率与 $\theta$ 和隐藏编号集合无关，先验保持原样。

记 $H^2(P,Q)=\int(\sqrt{dP}-\sqrt{dQ})^2$。则 $D\le H^2(P_+,P_-)$。逐步自适应实验中，每步在给定同一历史时的条件 $H^2$ 若至多 $c_j$，则联合 $H^2\le\sum_j c_j$。可逐步积分 $\sqrt{dP\,dQ}$，每步损失至多 $c_j/2$。以下各步用条件 $\chi^2$ 上界控制条件 $H^2$，仅在截停前且两种历史共同可行时计算。

**PR。** 条件于全高事件，隐藏高质量集合给定时，每次均匀有放回抽自 $2(d-m)$ 个编号。给定此前已见高质量编号后，各符号内尚未见的归属仍均匀。若符号 $s$ 的已知高质量编号数为 $c_s$，下一次抽到该符号的新编号的概率为

$$
\frac{d-m+s\theta h-c_s}{2(d-m)} .
$$

每个已见编号的重抽概率完全相同，新编号在各自符号的未见集合内均匀，故比较三类事件即可。两个新编号类别各自的概率至少 $1/3$，两世界之差的绝对值为 $h/(d-m)$。单步 $\chi^2$ 至多 $8(h/d)^2$。

**EVAL。** 当且仅当已揭示的**不同低质量编号数**达到 $\lceil m/2\rceil$ 时提前截断用于比较的记录。预知编号的重复点名没有信息增量。若在符号 $s$ 上已揭示 $c_s$ 个高质量和 $l_s$ 个低质量编号，对任意尚未揭示的该类编号，点名后出现低质量的概率为

$$
\frac{m-s\theta h-l_s}{d-c_s-l_s}.
$$

因为策略仅能依赖已知记录，固定该记录后的隐藏归属在剩下编号中仍可交换。截停前 $l_s<m/2$，分母至少 $d-n-k\ge63d/64$，故概率在 $[\varepsilon/3,2\varepsilon]$ 内，两世界之差至多 $3h/d$，单步 $\chi^2$ 至多 $36(h/d)^2/\varepsilon$。新发现低质量编号的期望数至多 $2k\varepsilon$，截停概率至多 $4k\varepsilon/m\le5k/d$。若把重复点名也算作新发现，策略可以反复点名已知低质量编号，后一个概率界会失去依据。

**回到完整日志。** 没有截停且所有 PR 均为高质量的路径，其全部条件似然与截停实验相同。其余路径对判别量的贡献至多为混合概率。因此

$$
D\le n\eta\varepsilon+\frac{5k}d+
       (8n+36k/\varepsilon)(h/d)^2
  \le\frac1{16}.
$$

最后一步用 $n\eta\varepsilon\le\varepsilon^2/64$、$k/d\le1/128$、$n\delta^2\le1$ 及 $k\delta^2/\varepsilon\le1$。此外，

$$
D\le (n+k/\varepsilon)\delta^2/16.
$$

当 $\delta^2<\varepsilon^2$ 时由 $(n+k/\varepsilon)\delta^2\ge1$ 立即得到。反之代入 $1/d\le\varepsilon/128$ 和 $n\ge1$ 即得。故同一个先验已给出

$$
R\gtrsim\delta^2\asymp\min(\varepsilon^2,U_-),\qquad
R_{\rm ub}\gtrsim U_-.
\tag{4}
$$

避免直接对未经截停的两世界使用全路径 KL。少数低质量或大量点名的历史可能在另一世界概率为零，KL 可为无穷。上面只在共同支持的截停历史上使用逐步界，并将坏事件按其实际概率单独计入。

## 4. 隐藏增量的下界

取 $b=\lceil4n\varepsilon\rceil$、$L=\lfloor d/b\rfloor$。有 $1\le b\le n$，$bL\ge127d/128$。将 $d$ 个正负编号对拆出 $b$ 个互不重叠的块，每块 $L$ 对，余下编号保留基底概率。所有编号先给 $(1-\varepsilon)r_i$。每个块 $j$ 独立均匀隐藏一对，独立取公平符号 $\sigma_j$。给这对的正负编号分别另加 $\varepsilon(2+\sigma_j)/(4b)$ 和 $\varepsilon(2-\sigma_j)/(4b)$。覆盖整个词表的基底保证正支撑，混合结构给出 $\mathrm{TV}(q,r)\le\varepsilon$。目标为

$$
\mu_q=a\sum_{j=1}^b\sigma_j,\qquad a=\varepsilon/(2b).
$$

**加强实验。** 预给 $n$ 个 PR 的来源标记。每次以概率 $\varepsilon$ 来自增量，此时均匀选块并直接揭示该块的隐藏位置和符号，再按相应概率生成编号。其余 PR 编号来自均匀基底，但日志仍给 $q_I$。将这部分每次回传也允许转成一次任意点名，连原有 EVAL 一起总共不超过 $n+k$ 个探针。探针只要指定到隐藏对的任一成员，就揭示位置和符号。该加强实验能模拟原策略，尤其覆盖基底 PR 恰好命中隐藏编号的情况。

**自适应探针。** 来源标记直接揭示的块数期望至多 $n\varepsilon$。对其余任一块，给定其他块的参数、标记和算法独立种子。沿该块每个试探均未命中的分支，记预定会点名的不同对数为 $c$，至多 $L$，重复点名可略。该块的隐藏位置均匀，命中概率为 $c/L$。令 $U$ 在 $1,\ldots,L$ 均匀，实际使用在此块的不同探针数至少为 $\min(U,c)$，其期望至少为 $c/2$。即使跨块自适应，逐块积分后相加，也得探针首次揭示的块数期望至多 $2(n+k)/L$。这一论证没有把已排除位置后的单步成功概率固定为 $1/L$。

设块 $j$ 的揭示概率为 $q_j^*$，$\bar q=b^{-1}\sum_j q_j^*$。则

$$
\bar q\le\frac{n\varepsilon+2(n+k)/L}{b}\le\frac14+\frac4{127}<0.3 .
$$

**可偏估计器。** 给定完整加强记录 $\mathcal D$，未揭示符号仍独立公平，后验方差的平均为 $a^2b(1-\bar q)$。故

$$
R\gtrsim\frac{\varepsilon^2}{b}\asymp
\min(\varepsilon^2,\varepsilon/n)
\asymp\min(\varepsilon^2,U_+).
$$

最后一步用 $k/d\le1/128$。

**统一无偏估计器。** 令 $Z_j=E[\sigma_j\mid\mathcal D]$，它等于已揭示时的符号或未揭示时的零。虽揭示事件可以依赖其他已见符号，各 $Z_j$ 仍然两两正交，因为给定记录后各符号条件独立。若 $T$ 对每个允许参数无偏，则 $E[TZ_j]=E[T\sigma_j]=a$ 且 $E Z_j^2=q_j^*$。用 Bessel 不等式和 $E[T\mid q]=\mu_q$，

$$
 E(T-\mu_q)^2
 \ge a^2\sum_j(1/q_j^*-1)
 \ge a^2 b(1/\bar q-1)
 \gtrsim\frac{\varepsilon^2}{n\varepsilon+2(n+k)/L}.
$$

若任何 $q_j^*=0$，$E[TZ_j]=a>0$ 已否定无偏性。由 $1/L\le128b/(127d)$、$b\le1+4n\varepsilon$、$n/d,k/d\le1/128$ 及 $1/d\le\varepsilon/128$，

$$
n\varepsilon+2(n+k)/L
\le4(n\varepsilon+k/d).
$$

故 $R_{\rm ub}\gtrsim U_+$。和式 (4) 分别取较大下界，利用两项和至多为较大者的两倍，即得式 (1)。这也涵盖 $n\varepsilon$ 很小、只有一个隐藏对的情形。

## 5. 边界、代价和复核记录

**同价总预算。** 若一次 PR 和一次 EVAL 的成本相同，总预算为整数 $N\ge2$，且 $d\ge128\max(N,1/\varepsilon)$，预先分配 $n+k=N$ 时，近乎平分即可达到无偏风险 $\Theta(\varepsilon/N)$ 与允许偏差的 $\Theta(\min\{\varepsilon^2,\varepsilon/N\})$。下界对自适应决定两类次数的策略也成立，因为这类策略可在更强的 $n=k=N$ 实验中模拟。该结论给出常数倍保证，精确最优分配比例仍取决于成本和表。

**可迁移范围。** 最坏表取两类等量相反分数。实际节点上头部排序限定单项质量、不能独立点名、返回概率有舍入、剩余表与行为律相互依赖等情况都需重新核对。给定一个节点和固定权重 $\omega_h$，对应组更新贡献乘以 $\omega_h$，风险乘以 $\omega_h^2$。多个节点共享预算时，单节点的两预算下界不能直接逐节点相加。已知代理为均匀分布这一条件用于上界中的最小单项概率和下界的可交换性。单凭总变差半径不能把本结论外推至任意非均匀代理。

**有限算术复核。** 用 Python 标准库有理数和整数平方根复核 448 组边界参数。$\varepsilon$ 取 $1/8,1/9,1/16,1/127,1/128,1/1000,3/250$，$d$ 取 $\lceil128/\varepsilon\rceil$、该值加一、$\lceil2048/\varepsilon\rceil$、$\lceil2^{19}/\varepsilon\rceil$。令 $J=\lfloor d/128\rfloor$，$n$ 取 $1,2,\lfloor J/2\rfloor,J$，$k$ 取 $0,1,\lfloor J/4\rfloor,J$。各组逐项检查删减数取整、概率和与总变差、PR 和 EVAL 似然界、判别量数值界、块尺寸和命中界、式 (2) 的等阶关系与式 (3) 的代数上界。这些检查覆盖整数边界，连续参数结论依赖前述证明。
