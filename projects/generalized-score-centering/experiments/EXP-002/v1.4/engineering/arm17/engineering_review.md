# EXP-002 v1.4 arm17 engineering review

审查范围：本地 arm17.py、state17.py、report17.py、build_arm17.py、test_arm17.py，EXP-003 单机六卡依赖和固定作者发布件。没有启动焕新任务、没有接触真实模型或 NPU，审查时间 2026-12-18。

## 输入和部署一致性

- build_arm17.py --check 通过，test_arm17.py -v 为 7/7，约 80 秒。
- 重新读取 v1.1 发布件 release_6486504.tar.gz 后，release.json SHA-256 为 76c83fe4c2c66cd63b2e502e386a20fb8db2878e26f2975152e3e61788527c4e，185 个清单文件全部匹配。
- 1.7B 逻辑设备槽为 0,1、2,3、4,5。发布件的 probe.py、paired_step.py、fast_learner.py、six17.py 与 v1.1/EXP-003 原始入口逐字匹配。物理卡映射必须在 Execution Freeze 中以本次容器 npu-smi 回执为准。
- 本地题表 768 行由 758 个唯一语义 ID 构成，种子间重合为 3、3、4，和 smoke/test 无重合。该题表属于正式草案，未替代冻结执行协议。

## 已通过

- 截止时间解析只接受显式时区，硬截止为 2026-12-19 10:33:00 +08:00。
- 三对逻辑槽的私有设备映射和 A learner 本地设备 1 的单元覆盖通过。
- first、resume、continuous、verify 的控制器 CPU 夹具通过。
- 原作者历史工程签名、恒奖励零更新、写盘中断、32 步滚动保留、完整参数计数和状态恢复的离线测试通过。
- 已做一次故障注入，证明旧验证链能发现错误的摘要与轨迹内容，故障现场不会覆盖旧运行。

## 未通过或需修复

### 阻断 P0：checkpoint master 内容没有由 finish 验证

state17.verified_pair() 读取的是每步封条、trace 和 continuous control trace，没有调用 learner_state._read/load_rank 去重新哈希 A_000.pt 的 master、BF16 投影、SGD 状态和 RNG 内容。
在本地真实控制器夹具中，仅在第二步保存前将每个 A master 临时加 0.5，仍保留旧 trace 状态，故障注入结果为三对均显示 stale_master=True，但 finish() 和 verify 仍生成 COMPLETE。这违反了门禁要求。修复后必须对每个 seed、每一步从 checkpoint 载荷独立加载并核对：
1. A_000.pt 的参数布局和总数 1,720,574,976。
2. master SHA-256、BF16 投影 SHA-256、optimizer SHA-256 与 step trace。
3. 该步绑定值、文件 SHA-256、写盘封条。
4. 每组八条 RNG 状态和每步最后状态。
5. 1.7B 单臂 SGD 的 lr=0.01、momentum=0、weight_decay=0、clip=1。

在该修复和新的故障注入回归之前，审查结论为 BLOCKED / NOT READY。

### P1：异常停止标记覆盖不全

arm17.child() 只把 ValueError、KeyError、TypeError 写为 stopped_<slot>.json。resume17.resume() 和底层模型/设备调用会抛出 RuntimeError、OSError、TimeoutError、ArithmeticError。这些异常可能在子进程失败后由父进程保留 failure.json，但不会写入永久停止标记，重试时 check_stops() 可能允许错误状态继续运行。需要明确可恢复设备中断与数据/协议/数值错误的分类，并对后者追加原子 stopped receipt。不要把所有瞬时设备重启无条件封死，须记录分类字段和重试理由。

### P1：发布件路径和依赖未自洽

arm17 依赖固定绝对路径 /root/work/hajimi2026/releases/gsc11-six-6486504be6、/root/work/filestorage/datasets/exp002-countdown-v0.6 和 /root/work/filestorage/models/Qwen3-1.7B。当前远端已经有 0.6B v1.4 项目目录，且 release 路径并不存在。训练任务脚本必须先把固定发布件 tar 解包到该路径，再执行 probe.initialize()。JAX 无关 arm17，仅 0.6B measure14 需要。应在 Execution Freeze 明确 root、tar SHA、model/data pins、镜像 versions、实际 ASCEND_VISIBLE_DEVICES 与 host physical IDs。

`definition()` 只记录 torch、torch-npu、transformers、verl 的当前版本，没有和冻结的 Python 3.12.13、PyTorch 2.10.0、torch-npu 2.10.0、Transformers 5.5.4、veRL 0.9.1 做强制比较。版本漂移会被写入报告但不会阻止 COMPLETE。Execution Freeze 必须增加版本断言，或把这种差异明确标记为 BLOCKED。

### P1：报告和 1.7B A32 状态仍为草案

execution_freeze_template.json 明确 DRAFT_NOT_FROZEN，protocol_draft.md 表明正式 A32 未批准、A32 manifest 为 NOT_RUN。不能将工程门禁称为正式训练结果。A32 训练需新版本执行冻结、研究者批准、独立 GPT implementation audit 和真实任务回执。

### P2：旧逻辑设备与物理设备字段缺少联合约束

report17.stage_result() 只检查 per-pair visible、seed、deterministic、release、THP。应额外把同一次 top-level environment 记录的六张 physical IDs 和 ASCEND_VISIBLE_DEVICES 绑定到 identity，防止只传逻辑 pair 而回执来自不同 host/container。

### P2：时间/成本记录应区分折算前后

timing_budget.csv 中 arm17_32_step_wall_conservative=21073.16 秒与公式 (...)/0.70 不相符。原始不折算值约 21073.16 秒，按 70% planning factor 后约 30104.61 秒，即 8.3624 小时。8.36 小时和 50.17 卡时数值对应折算后值，需在表内更正字段命名和公式，避免审查人误读。

## 审查结论

当前代码是有价值的工程草案，7/7 离线测试和发布件核对通过，历史真实 1.7B 双臂/恢复证据可复用。由于 P0 checkpoint 内容验证漏洞以及 P1 部署/异常停止和 Execution Freeze 缺口，当前不能通过独立实现审查，不能启动 1.7B 正式 A32。修复后需重新运行本地夹具、故障注入、build checksum 和独立 GPT audit，再创建新的 Execution Freeze。
