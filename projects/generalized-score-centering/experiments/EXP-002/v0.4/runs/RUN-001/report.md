# EXP-002 v0.4 RUN-001

2026-12-13，北京时间。**`BLOCKED`，正式训练 0/6，参数更新 0。** Qwen3-0.6B、1.7B 后训练模型均在唯一一次格式重试后未达到奖励门槛。两端在 13:02 前完成各自全部 32 组重试，13:04 完成独立的四卡确定性重放。双机共享输出位于 `/root/work/filestorage/ckpt/exp002-v04`。[部署记录](../../report.md) · [协议](../../spec_v0_4.md) · [运行清单](run_manifest.json) · [论文对照和失败归因](reward_diagnosis.md) · [预检独立审查](result_audit.md)

## 奖励门禁

每个模型分别要求至少 13 条正确、7 个混合组、参考表达式通过及真实奖励下的有效全参数梯度。混合组指 8 条响应中正负奖励都出现的题组。每轮各模型使用同一验证集前 32 题，各 256 条。首轮与格式重试独立判定。

| 模型 | 轮次 | 正确 / 256 | 混合组 / 32 | 格式错误 | 语法错误 | 用数错误 | 值错误 | 截断 | 实测有效梯度组 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 0.6B | 首轮 | 0 | 0 | 252 | 0 | 1 | 3 | 19 | 无 |
| 0.6B | 唯一重试 | 0 | 0 | 234 | 6 | 13 | 3 | 4 | 无 |
| 1.7B | 首轮 | 7 | 2 | 125 | 0 | 12 | 112 | 2 | A，组 8、22 |
| 1.7B | 唯一重试 | 0 | 0 | 204 | 0 | 3 | 49 | 4 | 无 |

截断是独立标记，可与格式错误重叠。1.7B 首轮正奖励率 2.734375%，混合组率 6.25%。其他模型轮次两项均为零。首轮 1.7B 未达标导致两节点联动停止，0.6B 已有组 0 至 2、16 至 26。按原配置续做 3 至 15 和 27 至 31，逐组核对且每组仅计一次。唯一格式重试绑定新渲染提示，脚本与固定文案见 [dcc76d0 对应实现](reward_continue.py)及[审查范围](g02_gradient_review.md)。原始轨迹和命令证据见[首轮](run001-g02-first.tar.gz)、[重试](run001-g02-format.tar.gz)、[作业日志](logs/)。

![每个模型和轮次的正确数、混合组数和逐题分布](figures/reward_gate.png)

32 道预检题来自同一验证集，轮次共享种子。全部 1,024 条记录可用于错误分析。门禁样本有组内相关，题目与轮次重复，无法将其视为 1,024 道独立问题或用来估计训练效应。[汇总](reward_summary.json) · [逐组结果](groups.csv) · [门禁指标](metrics.csv)

## 真机记录

首轮 `run001-g01` 在三步梯度对照停止。两模型相对差分别为 0.018357 和 1.533389。独立逐位置 VJP 与整段 BF16 归约的对照见[原始失败审查](gradient_audit.md)及[复审](reduction_review.md)。首轮现场见[原始归档](run001-g01.tar.gz)。

第二轮 `run001-g02` 使用提交 `8fb620fb77d31c1fe48c4ee0c00c74576f708cdf`，每段保留完整因果历史，至多四段全参数梯度以 FP32 累加。原提示下 32 项概率对照均通过。最大坐标差、TV、KL 均为 0，最大行归一误差 4.6199696979165594e-7，阈值 2e-6。八步前缀对照相对误差在 0.6B A、B 和 1.7B A 上分别为 0.01476959、0.01478718、0.00993714，阈值 0.015625。两模型 1024 token 梯度测试在 batch 8、4、2 均耗尽显存，按协议回退到 1。1.7B A 满长反向通过，310 个张量共 1,720,574,976 个参数，梯度范数 4233.454，峰值 54,951,786,496 字节。0.6B A、B 满长反向通过，各 310 个张量共 596,049,920 个参数，范数分别为 6094.602 和 6092.693，累计峰值 48,130,830,336 字节。[满长原始记录](run001-g02-gradient.tar.gz) · [独立复审](g02_gradient_review.md)

## KV 平铺对照

在两端逻辑卡 2、3 上复用 g02 的 batch 8 轨迹，分别在 8、35、128 个位置进行完整参数反向。九组内的 q 哈希、损失和参数梯度均一致。8 和 35 个位置的峰值显存上升 0.9% 至 2.8%。下表为 128 个位置的配对测量，单位为十进制 GB 与秒。0.6B A 在测量结束前做梯度检查，其他两组在检查前同步设备并记录读数。每项只有一次对照，同批量吞吐收益尚不明确。

| 模型与臂 | 原峰值 | 平铺峰值 | 降幅 | 原耗时 | 平铺耗时 |
|---|---:|---:|---:|---:|---:|
| 0.6B A | 20.29 | 12.03 | 40.7% | 212.81 | 214.70 |
| 0.6B B | 19.82 | 11.54 | 41.8% | 206.03 | 203.17 |
| 1.7B A | 27.73 | 21.98 | 20.7% | 185.87 | 186.32 |

0.6B A 用闭包传递起止位置，其他两组使用提交 `1a70ac3` 显式传递起止位置。部署的采样路径和梯度系数沿用 g02。平铺版单独存档，使用前须独立通过满长及其余门禁。[九组数据](kv_comparison.csv) · [重算脚本](kv_summary.py) · [实机对照](flat_compare.py) · [Worker 输出](flat-probe/worker.log) · [主节点清单](flat-probe/index.json)

## 自动接续

主节点预检作业 `j-f5f02d82a8bb0ec4b9535cd622fa`，Worker PID `1035`。主节点接续作业 `j-44345dc5b1b94b1485a6455b13d2`，Worker PID `1514`。两端接续从 `WAITING` 进入 `STOPPED`，首轮 11:30 停止。0.6B 补齐及其格式重试的 hx 退出码 3 均来自奖励条件判定。详见[接续脚本](continue_g02.py)及[候选入口复审](formal_rereview.md)。

候选正式提交 `0e60d216c2cde72390a922584053987f519a4cbb`，GitHub 对应提交 `8707b487f7379a87b2cd5fad7326ffa093c4e14ff01b19c148bf0e0a7d09d373`。首次导出触发 CRLF 转换，缺少单机配置和测试快照，[9 项测试报错](formal_release_0e60d21.log)。修正导出后逐个核对 Git 原始对象，[发布包 33 项通过](formal_release_0e60d21_lf.log)，[真机复核 35 个运行文件及梯度证据](deploy_0e60d21.log)。备用平铺 KV 实现另有一项回归，128 token 反向峰值下降 40.7%，8、35 token 略升。采用平铺版需另行执行四阶段预检。[显存探针](memory-probe/index.json)

部署包 SHA-256 为 `1325313439277228c1ac45587656a5f1296cd7c862c198bacb10e82599c5617d`，[发布清单](release_0e60d21.json) 的 SHA-256 为 `f4c4b0c344cefbeb518f0b640f2d7a24b49e64c1ab8e17ad0555165df6027bca`。从仓库根目录查询双机进度。

```powershell
hx exec --profile gsc-2x4 --timeout 90 --file projects/generalized-score-centering/experiments/EXP-002/v0.4/runs/RUN-001/progress.py -- run001-g02
```

## 复核与决策

Windows 代码测试 34 项、补齐和重试测试 2 项通过。以下命令在 v0.4 目录运行。复核使用 Windows Python 3.14、NumPy 2.4.1 和 Matplotlib 3.11.2，输出目录应为空。`verify_reward.py` 已在双节点共享存储执行，核对 tokenizer 解码、EOS、题目、梯度与两轮证据，分别产生归档内的 `verification.json`。离线脚本重算原始文本奖励、逐张量范数、配对记录和哈希，完整概率行按协议释放。四卡重放记录单独保存。[采样重放](replay_sampler.py) · [重放与归因统计](failure_analysis.json)

```powershell
py -3.11 -B -m unittest discover -s code -p 'test_*.py'
py -3.11 -B -m unittest discover -s runs/RUN-001 -p 'test_reward_continue.py'
py -3.14 -B code/verify_archive.py
py -3.14 -B runs/RUN-001/rebuild_gates.py --output ./check_run001
py -3.14 -B runs/RUN-001/diagnose_reward.py ./check_run001/failure_analysis.json
py -3.14 -B runs/RUN-001/plot_gates.py ./check_run001
```

因奖励门禁未通过，真机 SGD 更新、检查点恢复、正式 Execution Freeze、两模型六个条件均未执行。训练检查点数量 0。H1 的非零 TIM、H2 的全参数跨 token 能量、H3 的基线与留出方差差、H4 的大模型复测均待验证。训练轨迹和 lag 16/64 权重缺失，正式组级 bootstrap 执行 0 次。现有结果支持暂停 EXP-003，下一版方案须由研究者决定后重新冻结。[原论文差异和建议](reward_diagnosis.md)
