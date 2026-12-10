# EXP-001 RUN-001 验证与复现

**VERIFIED** · 协议 v0.2 · 执行状态 **COMPLETE**

协议基线 `5bca2ab3dea63b36cbcb8a9a1c7e034876c4d2ca`，正式执行与代码提交 `5bf1e5c27071095ff50d291e7a3720ed18368413`，受审源码 Git tree `e8bc0d8253de0ae3e041697f9a2f1ba675ccac52`。规范原始字节 SHA-256 为 `733e2688bdc295d58a70ddae5bcbd6c5a5f133762f186264f52662e04f1833ae`。 [Protocol Freeze](../../../protocol_freeze.md) · [代码审查](implementation_audit.md) · [Execution Freeze](execution_freeze.json) · [Manifest](../run_manifest.json)

## 复现入口

在 RUN-001 的 `code/` 目录执行以下单条命令。九项实验各有独立测试，`-f` 在首项失败时停止。正式运行之后，在同一 910B2 主机上此命令通过 9 项实验测试与 3 项基础测试。 [原始测试日志](../logs/reproduction_tests.log)

```sh
env LC_ALL=C ASCEND_RT_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= python3 -B -m unittest discover -s tests -v -f
```

复现正式入口时，从受审提交创建干净的 Git worktree，在同配置的单卡 910B2 主机上执行。源代码中的路径用于定位该 worktree 的 RUN-001。该次运行产生独立归档。

```sh
git worktree add --detach /tmp/gsc-exp001-replay 5bf1e5c27071095ff50d291e7a3720ed18368413
cd /tmp/gsc-exp001-replay/projects/generalized-score-centering/experiments/EXP-001/runs/RUN-001/code
mkdir -p ../verification
env LC_ALL=C ASCEND_RT_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= python3 -B -m implementation.runner --freeze 5bf1e5c27071095ff50d291e7a3720ed18368413
env LC_ALL=C ASCEND_RT_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= python3 -B -m implementation.runner --run
```

静态检验通过 10 个 Python 文件的编译与导入检查。初版的代码路径匹配缺陷已在受审提交中修正，两个提交的原始 Smoke Test 均保留。同机正式运行产生 3,816 条比较，其中 3,748 条有理数或结构精确检查、68 条独立浮点复算。最大绝对浮点误差 $3.552713678800501\times10^{-15}$ 出现在 P0 的 `zero.float.local`，阈值为 $10^{-12}$。正式 `error.log` 为空。 [静态检查](../logs/static_check_5bf1e5c.log) · [Smoke Test](../logs/smoke_test_5bf1e5c.log) · [指标](../metrics.csv)

正式原始产物包 `gsc-exp001-run001-raw-5bf1e5c.tar.gz` 的 SHA-256 为 `775962aad0410a6327357fbc24c571cc357e7d7e525ffec4ad658242da27bb72`，位于 `/root/work/hajimi2026/`。所有计算依赖 Python 标准库，本地渲染图 1 单独使用 Matplotlib。图 1 直接读取精确结果的 P5a/P5b 多项式与最优点，曲线的二次 Bézier 控制点以有理数计算。 [绘图源码](../figures/plot_p5.py)

## 主张与证据

- **P0** 对照 v0.2 的轨迹表与三个基线点，入口为 `baselines.p0`，归档为 `P0.trajectories`、`P0.objective_values`，在报告 P0 项引用。$B=11/2$ 时二阶矩 $85/8$、方差 $83/8$。
- **P1** 对照 v0.2 的动作基线性系统，入口为 `linear_cases.p1`，归档为 `P1.full`、`P1.missing`、`P1.restricted`，在报告 P1 项引用。三套精确系统的秩为 $3,2,2$，受限核由共同平移张成。
- **P2** 对照引理 L、推论 M 和 v0.2 满秩与降秩输入，入口为 `linear_cases.p2`，归档为 `P2.A`、`P2.B`，在报告 P2 项引用。满秩边界的三个维数都是 $8$，$B$ 的非唯一性由核基与 $M$ 见证。
- **P3** 对照 Idea §2.5 的两条二次恒等式，入口为 `variance_cases.p3`，归档为 `P3.results`、`P3.two_action` 和两套系数，在报告 P3 项引用。方差差额是 $4/75$。
- **P4a–P4c** 对照 v0.2 的条件协方差恒等式，入口为 `variance_cases.p4a`、`p4b`、`p4c`，归档为对应实验的 `prefix`、`cross_left`、`cross_right`，在报告 P4a–P4c 项引用。两侧依序为 $-1/2,0,0$，第三例同时满足前缀内 $R^2$ 变化。P4c 的 Reward 与梯度采用基 $(1,\sqrt2)$ 的有理系数。
- **P5a–P5b** 对照 v0.2 两条目标函数及最优点，入口为 `baselines.p5a`、`p5b`，归档为对应实验的 `local_objective`、`variance`、`objective_values`，见报告 P5a–P5b 两项与图 1。P5b 的两个基线是 $29/50$ 和 $4/25$。 [图 1](../figures/p5_objectives.svg)

[报告](../report.md) · [精确结果](exact_results.json) · [GPT 独立结果审计](../../../result_audit.md)
