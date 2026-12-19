# TASK-055 更新后理论独立复审

审查日期：2026-12-19  
审查范围：

- \`theory/interface_definition.md\`
- \`theory/packet_boundary_formal.md\`
- \`theory/packet_boundary.py\`
- \`theory/test_packet_boundary_general.py\`
- \`theory/qwen4_theory_receipt.json\`
- \`theory/closure_status.md\`

## 最终判定

**REVISION**

接口假设已经基本收口。新增定义明确区分编码端可见信息、解码端可见消息、独立私币、逐支持无偏、固定/可变码表、固定 96 bit 容量目标和固定轨迹风险范围。qwen4 receipt 也记录了 \`packet_boundary.py\` 与 \`robustness.py\` 的远端 PASS，且未触碰训练任务。

一般 \(n,m\) 证明仍未完全收口，存在一处必须修正的公式不一致。 \`packet_boundary_formal.md\` 将纯高端包写成 \(z^{nm}R(z)\)，但按模型、\`packet_boundary.py\` 和后续区间 \([n+t,\ldots]\)，正确形式应为 \(z^nR(z)\)。给定支持后，额外 \(m-1\) 层在纯支持上是确定的，因此不产生 \(z^{n(m-1)}\) 因子。该错误会使形式证明表述与精确脚本不一致。

此外，“UMVU 正交条件推出同一状态值”以及“相同幂次区间形成单一连通块”的一般 \(n,m\) 线性代数步骤仍写得过于简略。当前 \`test_packet_boundary_general.py\` 只验证 \((n,m)=(3,2)\) 和 \((6,24)\)，不能单独支撑所有 \(n\ge3,m\ge2\) 的定理。我的独立遍历检查对 \(3\le n\le10,2\le m\le12\) 的脚本连通性全部通过，但这属于辅助计算，不能替代正式引理。

## 需要补的最小改动

1. 将 \`packet_boundary_formal.md\` 的纯高端似然改为 \(z^nR(z)\)，并与区间及脚本统一。
2. 添加有限样本似然矩阵/零均值核的线性代数引理，明确说明如何由正交关系逐项约束状态值。
3. 将一般连通性命题写出端点、区间交叠和边界 \(n=3,m=2\) 的完整不等式，或把论文定理范围收窄到已证书覆盖的参数集合。

不修改 \`protocol_freeze.md\`。
