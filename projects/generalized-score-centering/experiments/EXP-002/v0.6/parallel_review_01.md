# EXP-002 v0.6 双机并行实现独立审查 01

2026-12-14，北京时间。审查角色为独立 GPT 子任务，范围为本地工作树、原始实验协议和传回的工程证据。工作树的 Git 基点为 `c206490a9eb71acf584161b82445f6d5f73c9a23`。本次含未提交源码，下表固定实际审阅内容。执行方须将新提交和运行包的文件摘要纳入 Execution Freeze。

**Implementation Audit 结论为 PASS，限下表实现。** 形式化训练的运行准入仍按协议核验真机证据。现有本地证据支持满长算子精度，完整 128 宽组合在双机三种子并发下的运行状态待执行方核验。六条件的 Result Audit 待取得正式数据。

## 关键判断

1. 正式入口通过发布包和代码摘要、模型、Tokenizer、g03 证据、恢复结果、目标主机、软件版本和双端命令校验。两个协调器使用独占锁、新轮次 UUID 和双向握手。每台机器物理卡 0 承载三个独立采样进程，各进程配一张学习卡 1、2、3。进程内可见卡号固定为 0、1。先完成 0.6B 三个配对种子，复核交接收据后放行 1.7B 三个种子。正式顺序和训练臂与协议相符。[入口](engineering/parallel_entry.py) · [调度](engineering/parallel_cases.py) · [冻结](code/run_experiment.py)
2. 主机负责 0.6B 的 A、shared0 和完整结果，Worker 协助其 B 臂与 B16/B64。Worker 负责 1.7B 训练 A、A64 和完整结果，主机协助 shared0。按 Human 的两机八卡自主调度授权，计算协助属于执行层变更。实际角色以新冻结的 parallel_cases、device_roles 和双机日志为准。旧版 device_plan_2x4.json 对应工程门禁，单独引用该文件会遗漏正式任务的跨机协助。[配对入口](engineering/paired_training_entry.py) · [大模型](engineering/large_training.py)
3. 每题四个宽度二微批，独立随机生成器沿用语义题号和固定偏移。0.6B 两机分别重放固定行为策略，在 SGD 前核对逐微批完整 token、FP32 q、有效长度和包含评分及优势的轨迹摘要。独立 FP32 master 和更新状态。常量奖励组仍计入归一化分母。连续第四个空批在 SGD 前落盘停机。模型间共 6 个种子条件，64 步 × 8 题 × 8 条合计 24,576 条唯一行为响应。[配对训练](engineering/paired_training.py) · [采样](engineering/fused_rollout.py) · [训练](code/training.py)
4. 八段反向在同一可微 KV 历史上进行，按段 FP32 累积。A 使用选中 log p，B 使用选中 logit 减去 detached 全词表 q 加权 logit。0.6B 七投影的 dW 逆序累加，dX 宽度四，1.7B 采用 RMSNorm 和 dX 图，读取同一学习器就地更新的权重，并检查存储地址。每八步发布配对索引，恢复时核对完整历史、参数、空批计数和最后一步的八题轨迹。[目标](code/objective.py) · [反向](engineering/accelerated_learner.py) · [KV](engineering/ordered_attention.py)
5. H1 用全词表概率方向和同一当前 Jacobian 的转置，核对策略漂移、数值和同权重重放分量。H2 使用 sum(R C_hat) / sum(F)，C_hat = F − L_hat，L_hat 使用四段 HT 位置权重。H3 的 8/4 个局部组按半数独立校准与留出，方差减项来自留出完整梯度的 Gram 矩阵。H4 在 1.7B 复测。每模型每种子沿用固定位置和行为轨迹，成对重抽题组 1,000 次并重拟合基线。[诊断](code/diagnostics.py) · [加速诊断](engineering/fast_diagnostics.py) · [统计](code/analysis_metrics.py) · [汇总](code/aggregate.py)

## 独立执行及证据复核

在本地 Windows 的 v0.6 下运行以下命令。使用 CPU 单测与日志统计量核对，无模型真机重算。

```powershell
py -3.11 -B -X utf8 -m unittest discover -s engineering -p 'test_*.py'
py -3.11 -B -X utf8 -m unittest discover -s code -p test_parallel_freeze.py -v
```

- 工程测试 216 项，214 项通过，2 项跳过，用时 391.758 秒。跳过项涉及 Linux flock 和进程生命周期。冻结专项 6 项全过，用时 1.322 秒。静态核对发布集合内 104 个 Python 模块的本地依赖均可解析。
- 逐成员读取两个 tar.gz，核对索引内的字节数及 SHA-256。A 包 535 项，整包 `f342e0973bb8fb1c31e617a4ded5930a078534affbd24e9944908d94f208d2ce`。B 包 583 项，整包 `6d37ed1915b22afd599432a09813e7a2ff5c122a7eacc903c08494ca09e5b319`。[A 包](logs/acceleration_a.tar.gz) · [B 包](logs/acceleration_b.tar.gz)
- 依据 B 包各探针 gradient.json 中 310 个参数张量的 delta_l2 和 reference_l2 分别按平方和开根再求比值。三项 forward.json 均记录 exact_probability=true，0.6B 两臂 q 张量摘要相同，三项标量梯度误差均为 1.6653345369377348e-16。保留 0.015625、2e-6、1e-12 原阈值。下表时间为探针的满长计算计时，整体吞吐还受采样、并发、检查点与诊断影响。

| B 包 probes 子目录 | 模型与臂 | 参数元素 | 重算相对 L2 | 1024 Token 探针耗时（秒） |
|---|---|---:|---:|---:|
| gsc14-wdx-0-seven-all-01 | 0.6B A | 596049920 | 0.002037471723384949 | 25.2403 |
| gsc14-dx7-0-b-4-check | 0.6B B | 596049920 | 0.002178689122765713 | 23.4835 |
| gsc14-dxgraph-1-full-01 | 1.7B A | 1720574976 | 0.009238245603170171 | 16.0437 |

## 执行和结果复核注意项

- B 包 vectors/engineering-14-eight-{0,1}-01 的两个八组测试分别为 10,657 和 26,322 个有效 token，56 和 32 次 q 检查最大误差为零。同步源码 sources/gsc14-eight-01/accelerated_learner.py 使用 TILE=32，旧有序 KV 路径和四投影配置。当前入口采用 TILE=128 组合。新版本应将同版本真实 smoke 的 q 一致性、跨机 A/B 摘要、有效 token 总数、有限非零梯度、更新及恢复证据与提交绑定。八组旧证据仅用于所测版本。正式入口 prepare 复核 g03 与恢复门禁，外部执行记录还需关联优化实现的真机 smoke。
- 当前协调器遇到梯度、概率、配对和恢复异常会联停并记录轮次。parallel_cases.py 第 115–118 行对后续启动的硬性拦截读取 logs/stopped.json，训练入口主要在第四个连续空批写入该文件。其他异常留在当轮 failure.json 和 run_manifest.json。启动方须排除科学性停机后才可按原配置恢复基础设施中断，禁止对任意非零退出无条件重试。建议将上述科学性错误也绑定持久停机记录，并测试新轮次拒绝重启。
- aggregate.py 第 96–105 行的跨种子汇总覆盖 A64 三个关键指标。归档报告还需从全量条件及每步日志补齐各臂梯度范数、更新量、实际改变步数、跨种子差异和统计口径。单种子 Bootstrap 标准差与跨种子标准差须分别标注。六个条件的原始证据、时间成本与可辨性待独立 Result Audit。

## 审阅文件 SHA-256

按 UTF-8 文本读取，将 CRLF 转换为 LF 后计算。正式包将 engineering 中的发布模块映射到 code 下，同名模块按内容核对。修改实现后按改动范围复核。

| 路径 | SHA-256 |
|---|---|
| `spec_v0_6.md` | `79f405b5fdbc918ea8059f171f249da7b652e67e8dd84f84ab486c05905953c8` |
| `protocol_freeze.md` | `4178048bcc57901c42c209ef041ad3ba51e047d0e317c055594cc5ff34f7dd0d` |
| `device_plan_2x4.json` | `268ffbbc94172cf0eccdab39127f9966d48ed32b08388cf3e13f0594a2add16d` |
| `launch_experiment.sh` | `cf692922d88a7783836f24c43f8bb62f1bb46dfa83f106142905bb75862d0f2b` |
| `package_formal.py` | `31caa127f5bb8716149b7b0813bdb6e1b1caee33ef34ad2cb5325657f6da2df0` |
| `code/run_experiment.py` | `6d0154b4f385d9cfa50766a4928d4b3a7e2cae5aae8963c09e066288ab6e5440` |
| `code/training.py` | `f640afb8d50a478eb3bc67cf94ae87fa1fff4604e51c6fa41870bf46f4bf4e80` |
| `code/objective.py` | `fe0e80ac86948b005ce2a98af2b2d88a0108e7d9c924714a0d3a5c8c1c217304` |
| `code/diagnostics.py` | `6ba2d56885cf0366fb30092174b2365bfea2826c7cbda9626bdf8af502d5d6fb` |
| `code/analysis_metrics.py` | `8d5ecae82ffb7b6b3677df1666d0cc3d76d81b07a75f8d91c56aafb6c34319ec` |
| `code/aggregate.py` | `fa938ea593ef0aac6a9fe9fea51a48e00d65c1493b553d3d73f93d3a6f0c8dda` |
| `code/precision.py` | `5c798d41c1227a32a6342cf1396e9701c695b10125a9bae00b85e107e8343333` |
| `code/verify_case.py` | `9e765ebd47a1eeed6c7e77fd9049aaa6ebd8e8141c9138541730f8e49327ee56` |
| `code/recovery_gate.py` | `5ba6e188fb9d00ef9bddfb34d3fda76ed8f642d1c1d255cf91b332ebc3a9cda1` |
| `code/preflight_2x4.py` | `2a915f18ad19725fd5e9245ec3a189d133f5ac5f5ebe31f74b565f8216cf5e59` |
| `code/preflight_8card.py` | `82683332a5eeb0f012753b2f97481637e867bd961d3a3978669f65b7bb54d82f` |
| `code/test_parallel_freeze.py` | `5c4bce46c704556ed9e1a287a7c0f3c254cb6720dd2c26ddaeca9e5d2ea366f5` |
| `engineering/continue_recovery.py` | `fa2d89e8cd3736fdeec63871fc1889eafd68b7e15958281822464ea69f023766` |
| `engineering/verified_g03.py` | `e508ead20d1e73a0c17fc6605e2b8e4b734d8ad339ab3ec8182629463265caf7` |
| `engineering/parallel_entry.py` | `4257010221cf24f44976c1e1bb796802c3eea94a7d28c9518a776ada552dc47f` |
| `engineering/parallel_cases.py` | `8972c48cc14bd73b811592eed59c4aab8e96f64238474a5e34564574c5a1b6c3` |
| `engineering/paired_training_entry.py` | `1026e1d4b49b4f249709d6b93b4c4c3647416d2a78238b56d1a0a75d39832854` |
| `engineering/paired_training.py` | `f66ebfa638e9fb40a57c9a4e664ebd17184adbb254c855cd9921eda229d9d9ae` |
| `engineering/large_training.py` | `36a90286e61fc2c670ef653e9147b106a4708baac61360e11a29b66394c2f6a2` |
| `engineering/parallel_diagnostics.py` | `77d0901766f194340c100a54f444d82c8c69b8b90fa8dca8af7d72a9b7f4cd6d` |
| `engineering/fast_diagnostics.py` | `b4250ab7862a21ba5482ca64b260260061c54e9bd571523b8bfccaf5c070b50c` |
| `engineering/accelerated_learner.py` | `f231fd419aa8ebff4e8c55933e80e7f26dbc48f274197fe74c88b4bf456008c4` |
| `engineering/fused_rollout.py` | `f36e921cf3287b08371b7da145e296c5d21aa24fa651dd0650155a17fc51f2b3` |
| `engineering/fused_behavior.py` | `17461c9f5e5e61ed144e39c36df18c2b946478f1cbbe02b0823c78cb0cb73b2a` |
| `engineering/block_replay.py` | `05198cc5ae1d1ae2d899a00207219ebba2457157deb5ea80a18249e58ec724af` |
| `engineering/exact_forward.py` | `1f6167268a6f21115fff3fc0680c246e64a026fd08303a381a8353a5ab3218d4` |
| `engineering/input_shapes.py` | `f2e8108ee926ed8d3b588e65902716f99c72e3c0025a3ae3325ae08e209c2ac7` |
| `engineering/ordered_attention.py` | `bc902509c41c296d0c6c3533533c3bb75a488a88267d0d600f7078d6b54acf02` |
| `engineering/graph_norms.py` | `70e6edf2bc72ec30610ec802b053e2bc075c10b2d050818d9ca097fb51799c8f` |
| `engineering/graph_dx.py` | `ad7a46f9f1efe382e117b5dbe74a6c53ac099982d26e537e9d24cface4ebe995` |
| `engineering/triton_kv.py` | `0c2e02bd3f4ba9a8546b7186ec838405829725024f58a3bcf21236806a0f584e` |
| `engineering/triton_kv_kernel.py` | `1a0a0c654600a32f2fcbaac741f7c1d94fcd82234c94fd51297f1c042b61b914` |
| `engineering/triton_projection.py` | `4e6ec7c313d5ded0ca7787a1f70fe610255dc33b98d77bf6b7d7c71a10a37bd1` |
| `engineering/triton_weight.py` | `781a275626a1780ab8fdefc79462b4f1313b41456b6724ace8247ff47dde0607` |
| `engineering/triton_weight_kernel.py` | `1beefd7886b898c3164f567e059ff6ca1a6b7d1fa14ff7dabb2df77da4fc7618` |
| `engineering/wide_replay.py` | `4fc10842cb6765b7fc28d583f57de3600ae60ee9651ee8a53a81a27f94f63df1` |
| `engineering/wide_exact_layout.py` | `f510e01beb8dfe51335840e8a2dba06224ba775272fd984b0ee872f45ed96a52` |
| `engineering/graph_sampling.py` | `22dac4940e83a4bc1f03378a4c56f51afd0cd19ed4d5cb119a5bedef9997c5fd` |
| `engineering/parallel_sampling.py` | `1c90ecbb02190853e4b314537d7053c9f05037ea8989c3498374675402d400d7` |
