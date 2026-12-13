# EXP-002 v0.4 正式入口及 KV 布局复审

2026-12-13（北京时间） · GPT 独立实现复审。核对 [首轮审查](formal_review.md) 六项修正、当前工作区代码和 [内存探针记录](memory-probe/index.json)。本次复核依据为本地归档及 CPU 测试，g02 的完整实机结果待实测归档。

## 放行判断

- **原版有条件通过实现复审。** 在正式发布提交中采用 `8fb620f` 的 `objective.py`，SHA-256 为 `f6786e2f6cefe08fd502afd254a73b9f5cf66f305bf3bb70f0401369063ebbcb`。本轮抽查的 15 项门禁文件中，仅当前工作区的 `objective.py` 与该提交有差异。两端 g02 完成全部四阶段、根清单为 `GATES_PASSED`，且正式入口复算门禁、发布摘要和环境均成功后，可按原版冻结执行。两模型 batch 1 满长前向只覆盖前向阶段，仍需完整反向、奖励和恢复证据。[正式入口](../../code/run_experiment.py)
- **平铺版可进入独立真机预检。** 本次候选 `objective.py` 的 SHA-256 为 `99367b6540f8b05af3abc225cadcc1947580d07953555498aa54170b90f55a12`。采用该实现时，以实际候选提交在新门禁目录执行两模型四阶段，保留原始 g02 记录。通过原阈值及发布核验后可沿用 v0.4。直接混用平铺版与 g02 将触发门禁源码哈希检查。[目标实现](../../code/objective.py)

## 六项复核

1. **冻结。** `export_release.ps1` 从 Git 提交导出文件清单。正式启动脚本纳入发布摘要，`parity.py` 纳入门禁校验。入口拒绝全零提交及文件不符的发布，双端核对命令、设备、框架版本与冻结摘要。实际执行需从含正式入口的最终提交导出，并按 `settings` 中参数顺序提交两个节点。两端先交换环境，节点 1 等候节点 0 移交。[发布脚本](../../export_release.ps1) · [启动脚本](../../launch_experiment.sh)
2. **短测。** `check_short` 绑定原三步 q 哈希、两臂 q 一致、三步及八步采样 token。`check_relative` 根据逐张量数据复算正分母和相对差，B 臂必须提供与 A 的比较。误报相对差及缺失字段的回归测试均通过。[门禁核查](../../code/run_experiment.py)
3. **恢复与交接。** `check_case` 在发布 `MEASURED` 前执行，复用到断点、跨模型交接和聚合。训练日志、排程、历史摘要、成对检查点、测评与诊断文件集合、行为及抽样位置均有校验。重新注入错种子、错臂和空证据清单，均被拒绝。跨进程中断恢复 CPU 测试通过。[验收](../../code/verify_case.py) · [恢复](../../code/training.py)
4. **H1。** `local_point` 使用 FP64 构造有效概率及差值，独立反传原始条件均值与中心化残差。单位 Jacobian 复测中，原始 logit 范数 `5.47503615e-9`，原始及中心化参数范数均为 `5.47503603e-9`。存储行失配分解另行保留。[诊断](../../code/diagnostics.py)
5. **未定义估计。** 首轮分母 `−0.25` 反例复测得到空点值、空标准差和空区间，保留 152 次有效重采样及 `nonpositive_held_out_denominator` 原因。配对情况也通过回归。[统计估计](../../code/analysis_metrics.py)
6. **组级区间。** 两种模型分别用 32/16 诊断组、8/4 局部组、64 测评组。新增 25 个组级指标序列。合成数据核对准确率、KL 和局部条件范数的各 1,000 次抽样与直接重建一致。局部指标按校准和留出分层，跨条件按相同抽样索引配对，CSV 同时导出点值及差值。[聚合](../../code/aggregate.py)

## 平铺证据与执行注意事项

已复核作业 `j-558f9daa5dd0d3ca1af48b45eed0` 的脚本摘要及索引。0.6B、A 臂、batch 8 下，长度 8、35、128 的两路径 q 哈希和前向损失相同，全参数梯度相对差均为 0。128 步反向峰值从 20.2903 GB 降至 12.0327 GB，下降 40.70%。8 和 35 步峰值分别上升 2.52% 和 2.16%。探针用闭包传递起止位置，工作区候选显式传入起止位置，两者均按层交替传递 K、V 张量并重建元组。证据覆盖到上述三种长度，1.7B、B 臂及 1024 步另需执行相应门禁。[探针](memory_probe.py) · [实机输出](memory-probe/j-558f9daa5dd0d3ca1af48b45eed0/stdout.log)

Windows Python 3.11 下 `test_formal.py` 7 项及 `test_time_reduction.py` 3 项通过。若打包原版，应同时使用对应的原版 `test_time_reduction.py`，当前平铺测试直接导入原版缺少的 `_checkpoint_part`。正式脚本中节点 1 等待 `node_0_verified.json` 时持续轮询，节点 0 失败后需由运行监督者处理其失败记录和续跑。执行期间应跟踪两个作业的状态。[正式测试](../../code/test_formal.py) · [时间分段测试](../../code/test_time_reduction.py)

本轮工作区 SHA-256 前 12 位为 `run_experiment.py 92fdcfb20dba`、`training.py 36293ae7a4ac`、`verify_case.py 65f6e8c8474e`、`diagnostics.py 58dd9c949070`、`analysis_metrics.py f97de6dab528`、`aggregate.py bfbbb235a2a2`。正式实验完成状态还取决于全部六个条件、聚合及独立结果审查。
