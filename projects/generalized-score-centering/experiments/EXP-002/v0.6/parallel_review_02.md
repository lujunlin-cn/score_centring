# EXP-002 v0.6 双机并行实现独立增量审查 02

2026-12-14，北京时间。独立 GPT Implementation Audit，输入为本地 Git 对象、[第一次审查](parallel_review_01.md)、[冻结规范](spec_v0_6.md)及[真机工程归档 C](logs/acceleration_c.tar.gz)。

**实现审查 PASS。** 结论限定于提交 `81d93da7e035cad1fe4b5ae0217d161dc44fd7fb` 对应的 114 项发布清单，`release.json` SHA-256 为 `7616b913261eec1f350503614dc2890a82813c7b88593b833d02f900a55bb1dd`。正式执行仍按已批准的运行门禁、双端 Execution Freeze 和停止标准进行。六条件的 Result Audit 另行开展。

## 发布边界和实现

从两个提交的原生 Git blob 独立构建清单。起点 `832a3cdaa807a2f7fc7d8583a9e4805bc124c12e` 有 111 项，清单 SHA-256 为 `dd04073ebd3754269d0b505abf076f64f0103ead09f0e36712e810b7c939b5b3`。中间提交 65d1344 多带四个依赖包外模块的实验探针。最终包保留原有 18 个 TEST_HELPERS，仅新增 probe_paired_distributions。107 个 Python 文件均能编译，静态导入检查覆盖本地工程依赖。工作区按 LF 规范化后与 114 项 Git 对象逐项相符。[打包程序](package_formal.py)

| 有变更的发布文件 | Git blob 内容的 SHA-256 |
|---|---|
| code/paired_distributions.py | db42b6d8b18f84656227e0fdcbbaf31520b9daa02afa1cdf836d065ef9751fbb |
| code/parallel_diagnostics.py | a56d37ebaf6c63ac5c47f5eb6e47b3dce146bed1d6b445eba5b06138765e2916 |
| code/probe_paired_distributions.py | e421c2ac383a8ceb972127c4c4be5aff915a39bf3776e45c4e8abcdc8a5a03d9 |
| code/test_paired_distributions.py | 4bf2de5b25c31c216bb6e3a869b13957a1db2b9b135df80f4c33fca4484e465c |
| code/test_parallel_diagnostics.py | e0ba772aee9d8ed707429bebb95305a5227bb33fe559e772d27b9849be1c0e73 |

- 对两模型，parallel_plan 将 distributions 及其计划写入冻结，实际 kernels 选择同一函数。执行期宽度 2、CPU 块 8、一个工作线程、最多两个未收取结果，按原位置顺序收取。正式版本的参数梯度、原始与中心化全序列 VJP、局部位置、奖励、SGD 和 Bootstrap 调用沿用第一次审查代码。[调度](engineering/parallel_diagnostics.py) · [全局冻结](code/run_experiment.py)
- 重放函数从当前可微学习器取得原始 logits，另起两个独立策略解码器和 KV 历史。初始与当前权重的存储地址须互斥，前后校验参数地址、版本和数据类型。按原行形状取得 FP32 概率，对图输出做副本，在 CPU 以 FP64 和原次序求九列统计。只对指标副本 detach，完整参数 VJP 仍在原始计算图上执行。保持 2e-6 初始及重放概率上限和 shared0 的零漂移断言。[概率重放](engineering/paired_distributions.py) · [完整诊断](code/diagnostics.py)
- 每块通过 Future.result 向上抛出错误。异常会退出绑定上下文并经过 Pair.guard、子进程和协调器联停。此前关于仅连续第四空批有持久停机标记的恢复限制继续适用。发生科学性错误后须保留该轮并停机，基础设施恢复依照冻结与历史哈希核验。[配对保护](engineering/paired_training.py) · [协调器](engineering/parallel_cases.py)

## 独立复核

本地 Windows、Python 3.11，以下三项共 29 个测试全部通过。覆盖独立解码器、就地恢复、尾块和无局部位置、单 ULP 与符号零、异常传播、两模型接线、全参数小模型诊断与执行冻结。归档 C 的 Linux 179 项测试对应起点 832a3cd，其中跳过 4 项。

```powershell
py -3.11 -B -X utf8 -m unittest discover -s engineering -p test_paired_distributions.py -v
py -3.11 -B -X utf8 -m unittest discover -s engineering -p test_parallel_diagnostics.py -v
py -3.11 -B -X utf8 -m unittest discover -s code -p test_parallel_freeze.py -v
```

C 包 SHA-256 为 `d177a05f90c32bc703a8f66e32ddad4cd460b91fe2cd276f2923520806c32fb8`，596 个索引成员均通过大小和摘要校验。逐条解析 probes/gsc14-dist-{0,1}-{02,03} 的 initial 与 restored 两套权重、首次及复用两次输出。将参考与候选 rows 重建为小端 FP64 并核对原始摘要，92,160 个标量对比全部逐位一致。另核对 384 组 p0、p、repeat 全词表摘要，均一致且记录最大误差为零。分布核本身与最终包的 SHA-256 相同。探针对照取自 2210709 的 diagnostics.py，差异为导入的 replay 入口，所调用的 distributions 函数正文摘要与最终版相同。探针用独立 logits 快照，仅测概率重放。[对照入口](engineering/probe_paired_distributions.py)

| 模型 | Token | CPU 工作线程 | 初始参考 / 复用秒 | 恢复参考 / 复用秒 | 证据 |
|---|---:|---:|---:|---:|---|
| 0.6B | 128 | 1 | 15.1195 / 5.6977 | 15.4947 / 5.8300 | dist-0-02 逐行 |
| 0.6B | 512 | 1 | 74.7515 / 34.0657 | 77.1085 / 36.0309 | supervisor/gsc14-dist-0-04.log 汇总 |
| 0.6B | 512 | 2 | 68.5912 / 31.9732 | 72.4293 / 34.5936 | dist-0-03 逐行 |
| 1.7B | 128 | 1 | 13.7625 / 5.4440 | 13.4383 / 5.4145 | dist-1-02 逐行 |
| 1.7B | 512 | 1 | 65.0222 / 33.2180 | 64.9728 / 32.6856 | dist-1-03 逐行 |

正式冻结使用一个工作线程。0.6B 512 Token 单线程四次对照由日志记录 exact=true，逐行合计仅计入具备原始 rows 的四个目录。全词表向量和实际权重以服务器记录的摘要核验。此包尚缺新概率核连同完整 NPU 反向的端到端探针，运行方应在真机 Smoke 和执行冻结中关联这项证据。

## 八组更新与配对恢复

- vectors/engineering-14-learn-{0,1}-01 使用本次受审的 accelerated_learner.py。核对各八个原始组文件、更新摘要、有效 Token 总数、最大 q 误差和恢复重放计数。0.6B 和 1.7B 有效 Token 分别 10,657、26,322，q 校验分别 56、32 次，最大误差均为零，各重放 8 组。该组证据补齐第一次审查指出的 128 宽学习端实测。
- paired/paired06-one-01 对 0.6B 两台主机的 8 组 × 4 微批分别核对 A、B 的初次和恢复后 token、q、长度摘要。逐组重算奖励映射及中心化优势、微批长度和组 q 摘要，核对 8 组全混合，正确 15/64，分母 12,181。每臂各组反向均记录 310 个张量。核对更新日志、检查点索引、BF16 摘要、FP32 master 恢复回执、优化器核验和 8/8 组重放。原始 .pt 与完整 q 张量留在服务器，本地核对限于可用的逐组记录、摘要和回执。[工程探针](engineering/probe_paired_step.py)
- 两臂共享行为输入，独立的梯度及参数更新如下。训练步用时为 1,006.940 秒，含装载、保存、恢复和重放的 done.json 计时分别为 A 1,474.233 秒和 B 1,463.225 秒。引用实测吞吐时需注明计时边界。

| 臂 | 梯度范数 | 更新 L2 | BF16 变化元素 |
|---|---:|---:|---:|
| A | 2.271219015 | 0.01000041777 | 1,118,183 |
| B | 2.270155668 | 0.01000042052 | 1,118,113 |

全部真机记录均属隔离工程压力题。六个模型与种子条件仍须独立留存正式更新、恢复、统计及结果审查记录。
