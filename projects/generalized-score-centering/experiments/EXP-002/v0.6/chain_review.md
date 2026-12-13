# EXP-002 v0.6 双机条件接续独立实现审查

2026-12-13 北京时间 · GPT 独立实现审查 · 监督程序 `7e381afdf760938768acd0c9efe14b43b023979e` · 正式实现 `2210709731f5e972f9049e5a02b01adff6ad6a9f`。

**PASS。** 允许在指定的主节点与 Worker 分别启动 `python continue_after_gates.py 0` 和 `python continue_after_gates.py 1` 等待 g02 门禁，允许启动 `python observe_gates.py` 归档门禁证据。正式采样仍需双节点通过、原始证据复核、两端环境核对及写入 `execution_freeze.json`。本审查覆盖本地代码、CPU 测试和已归档部署证据。执行方负责核实 g02 实时状态与实际训练结果。[正式实现审查](formal_audit.md) · [启动清单](formal_launch.json)

## 发布一致性

- 独立计算正式压缩包 `gsc06-formal-2210709.tar.gz` 的 SHA-256 为 `885586264dcad71c2d0ee886286c028b3f4ab63bde3179cc89a256efd9164090`。包内 `release.json` 的 SHA-256 为 `1c472d6d0d24e5015c210f5e9525b81f9a1cbbd272a20af34e047cb9e8f2de3e`。34 份运行文件与清单及所审查提交的 Git 原始文件内容逐一吻合。临时目录重新打包所得清单摘要一致。[打包程序](package_formal.py)
- 启动清单的三项来源摘要与部署作业的三项归档摘要均匹配。作业 `j-51ff9312e70ff9c4a50532df202a` 状态为 `SUCCEEDED`，退出码为 0，部署日志记录 18 项测试通过。[部署证据索引](logs/formal_release/index.json)
- 将正式入口指向本地解包副本，核对 `settings()` 验证的清单格式、参数顺序及命令。按 POSIX 路径语义生成的两端命令与启动清单完全一致。测试分别修改副本中的 `training.py` 和 `release.json`，校验均按预期拒绝。

## 等待、停止和证据保全

- 监督程序先验证容器身份与正式发布文件，每 20 秒检查两个节点的门禁记录。放行条件为两端 `NODE_PASSED`、全局 `GATES_PASSED`、同一运行身份及 `parity → gradient → reward → recovery` 的完整顺序。放行后再次校验发布文件。正式入口重读原始门禁、奖励与恢复证据并核对两端环境，在正式采样前写入执行冻结记录。[接续程序](continue_after_gates.py) · [正式入口](code/run_experiment.py)
- 本地临时目录模拟覆盖 3 个等待场景、12 个错误状态拒绝场景、正常放行、交接前主节点失败时终止 Worker 等待子进程、存在既往失败记录时拒绝自动重启。全部符合预期。已有 `attempts/*/failure.json` 时须显式恢复。交接前的失败联动依赖主节点写出该文件，异常断电或强杀时须由执行方核查进程与日志。
- 观察程序在两节点到达终态后以独占创建方式导出门禁证据。对符号链接、`.pt`、`.pt.pending`、普通 JSON 和日志的五类筛选测试均通过。归档保留 JSON 和日志，模型检查点原件由共享盘保管。[观察程序](observe_gates.py)
