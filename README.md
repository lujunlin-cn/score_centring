# Generalized Score Centering

2026 年 12 月 17 日，EXP-002 v1.2 达到冻结时限，状态 PARTIAL。三份 0.6B A32 快照共封存 117/120 题，936 条回答、250,342 个有效位置及 1,287 行风险记录通过独立复核。按已存 Gram，单位系数公开时钟已无法达到预定正向条件。确认缺 3 题，反向区间仍未决。[简报](projects/generalized-score-centering/experiments/EXP-002/v1.2/runs/RUN-001/report.pdf) · [实验报告](projects/generalized-score-centering/experiments/EXP-002/v1.2/runs/RUN-001/report.md) · [独立审查](projects/generalized-score-centering/experiments/EXP-002/v1.2/runs/RUN-001/result_audit.md) · [一键复核](projects/generalized-score-centering/experiments/EXP-002/v1.2/verification/replay_run.py) · [下一窗口计划](projects/generalized-score-centering/experiments/EXP-002/v1.2/next_window.md)

2026 年 12 月 16 日，EXP-002 v1.1 的 0.6B 扩展档已完成三个种子各 32 步的双臂训练。独立重建 393 项指标与 5,000 次配对重抽，冻结筛选判定通过复核。H3 反转和 H4 改善均为 0/3，机制强度未决。审查者可用一条命令从仓库重建统计。[独立审查](projects/generalized-score-centering/experiments/EXP-002/v1.1/runs/RUN-002/result_audit.md) · [原始报告](projects/generalized-score-centering/experiments/EXP-002/v1.1/runs/RUN-002/report.md) · [复算入口](projects/generalized-score-centering/experiments/EXP-002/v1.1/runs/RUN-002/verification/archive/README.md)

研究者保留 ICML 目标。理论查重后，候选贡献是判定已知奖励和中心分数能量时，整组风险在什么条件下可以确定。1.7B 单机六卡已通过双臂工程更新、完整 Gram 对照和恢复后第二步核验。研究主线、独立验证与扩模待研究者决定。[查重与决策](projects/generalized-score-centering/literature_notes/novelty_audit.md) · [精确反例与界](projects/generalized-score-centering/experiments/EXP-002/v1.1/review/identification.md) · [1.7B 工程报告](projects/generalized-score-centering/experiments/EXP-003/engineering/ascend-pair/runs/20261216/report.md)

## 历史版本

EXP-002 v0.6 为 `PARTIAL`。2026 年 12 月 14 日，双机联合恢复门禁通过。研究者暂停全量预实验，两个协调器均已退出。0.6B 三种子分别完成 3、4、4 步，共 11/384 个排程步、22 次臂更新、704 条唯一训练响应，完整条件 0/6。首个正式检查点在第 8 步。单机四卡待排期，EXP-003 等待完整统计与独立审查。原预算为预实验和调试 240 卡时、EXP-003 1,344 卡时，最多另加 200 卡时。[协议](projects/generalized-score-centering/experiments/EXP-002/v0.6/spec_v0_6.md) · [工程结论与四卡建议](projects/generalized-score-centering/experiments/EXP-002/v0.6/engineering/optimization_report_20261214.md) · [停机报告](projects/generalized-score-centering/experiments/EXP-002/v0.6/report.md) · [运行清单](projects/generalized-score-centering/experiments/EXP-002/v0.6/run_manifest.json) · [原资源预算](projects/generalized-score-centering/experiments/EXP-003/compute_budget.md)

EXP-002 v0.5 在 8 张 910B2 上完成 2,048 条响应的筛选和 1,000 次题组 Bootstrap。Qwen3-0.6B 在 A、C 两个裸表达式条件各为 0/256，触发联合停止。D 为唯一达到双模型筛选数值门槛的配置。独立确认待执行，正式训练 0/6，状态为 `BLOCKED`。[实验报告](projects/generalized-score-centering/experiments/EXP-002/v0.5/report.md) · [独立审查](projects/generalized-score-centering/experiments/EXP-002/v0.5/result_audit.md)

EXP-001 v0.2 使用 CPU 精确枚举验证有限维恒等式和反例。RUN-001 的状态为 `COMPLETE`，独立结果审计为 `VERIFIED`。 [项目](projects/generalized-score-centering/README.md) · [实验报告](projects/generalized-score-centering/experiments/EXP-001/runs/RUN-001/report.md) · [结果审计](projects/generalized-score-centering/experiments/EXP-001/result_audit.md)

EXP-002 v0.2 首轮在第 5 步之后停止，状态为 `PARTIAL`。[运行记录](projects/generalized-score-centering/experiments/EXP-002/runs/launch_verification/attempt_020c9cf/readme.md) · [训练脚本](projects/generalized-score-centering/experiments/EXP-002/code/)

EXP-003 的两份 Qwen3 Base 已通过单序列缓存重放预检，最长生成 32 token。[预检报告](projects/generalized-score-centering/experiments/EXP-003/preflight/runs/RUN-002/report.md) · [真机脚本及复现方法](projects/generalized-score-centering/experiments/EXP-003/preflight/protocol.md)

## Git 提交标识

执行和审计记录保留原仓库的 SHA-1 标识。GitHub 仓库采用 SHA-256 对象格式。镜像导入时核对了提交顺序、元数据、文件路径、权限和文件内容。文件本身的 SHA-256 校验值可直接使用。

| 用途 | 原始 SHA-1 | GitHub SHA-256 |
| --- | --- | --- |
| 协议基线 | `5bca2ab3dea63b36cbcb8a9a1c7e034876c4d2ca` | `b929e79f7ec48fe942da1b5f705d7946ba88d802eb1631fba041d2a29a6571c3` |
| 初版实现 | `5a226be154ed74d90aa47841c903c71b69ead8ec` | `77fb4dbf5f8afb7aadef348fe6f3a6839381cc9626a51bc64e67c0f6646992e0` |
| 受审源码与正式执行 | `5bf1e5c27071095ff50d291e7a3720ed18368413` | `3fef0f065300402ce6f35b44735acba9d9fbbc6f1309daa3302a17daf7a8a99c` |
| 经审计的结果归档 | `664d9c6f330a7b007672264687d20426eba82fb4` | `d1ad87e6245c053defb4a91e85790faec2301288b7c39a0cd541b12c39201f82` |
| EXP-002 协议冻结 | `fe71843efa9af0736aa4a5e418c82291216ee6de` | `9807ac018a4f9df752093524ca7f0ae2e60d1c7f46eb99bffc053eb554dc0072` |
| 训练及诊断实现 | `4318c3afd2567a66761e8a63127054ad535dff8e` | `d373cc5264d8428b0d56caaa0d9ae189f8ce8e48cd0ba94e98782b5e23b2964b` |
| 概率归一化修复 | `020c9cf431a32c630969ffc90be8901b6ace552b` | `2d926fffdbd3db48ce97c3bdc86a2dde7e02017a1bd33e57cdc36c12774351bb` |
| 首次启动记录 | `74dda71e9d0b9ef2e079b93efd7e9810cb3208b0` | `54e0d94363bd42f2696674f73aee037bcba1ab855c114197f2b92005a7f8d9b2` |
| 正式重启记录 | `9ec7d381d225e3b4fabd84a91bc158eb9f6d17fe` | `454a2d96b20bc6690f3ab4a2ac52e06abd2eecf5a3753520e7feb06ea0ecd190` |
| 采样同步优化 | `67c802616e9da565fa2bb2ab711cc3735c7272f1` | `eb9246ab077314abd15a78a55d6aa6542d7ac0a0cb197d59f2e7abefdbbc3ac3` |
| 接入 vLLM-Ascend | `318b0677d234d3e01521640993ffd43e501eef82` | `cc16c61089f2aadf42a060d0b9cb155b4da4af26ab289607df317b79bc36c613` |
| 采样器清理 | `8829cd069dd3410e4821e7f12e2e17317c2c0c10` | `fe7389304c922eb5cb800decb9f2188ad589a27805853dd336c41ee6cf74462b` |
| 批量重放校验及预检依赖 | `89cf18d547182ad7e5e3663d6b7d337733beff1d` | `c673734093e3f341f4c05fde999153c78a15c1d919f64e08be20df740298c21a` |
| EXP-003 原生预检 | `606458ef9c1064875b11b27c90681e4c1640984b` | `6ed7688c4c3655935dc6b689ef4aef4f4f0c71f603ae99b5a1cd30ea600045b8` |
| 算子对照及缓存检查 | `12040c83650b3993065ed79d09102aa533026336` | `e3b19f4a82e725273e2a1986900f08181f6537abcae3f5f7a5ea4af3922e6c00` |
| 双路径重放 | `b2d95ca72c311f236757c0a23ff22856f86dc667` | `709b92d6c4a3acc4341d8273f18270eb06f1c883c2871952cfdfc06a03ba361e` |
| 默认验收入口 | `f28679252445a8ff8df3b72a1098aa7ee088c032` | `b72848b33c9ff31251154538cd9dda048c832c56f594e15c8c380ae20c497424` |
| 预检报告及复算 | `d5611b67efba2883d77a5c634fdf840bc89b5dbb` | `e5d8eefb129f780b385350c2c2466f13fce7cd38827f425db8308ab4a2896ebf` |
| 真机脚本与停止记录 | `78500a38f710369f3364a1f1a1d7a8e77af31b97` | `4c72ff80957f4a29cc6dcb2a07697d1f92a5922f1f7e9cf88bab73a584d8b9ee` |

GitHub 副本中的受审源码树为 `6c4c1f0b8a47e8fe9a9383fbe308d3c9db861cb4c5ed2d891a057a37eec7726a)，对应原始树 `e8bc0d8253de0ae3e041697f9a2f1ba675ccac52`。

从 GitHub 克隆后，按复现文档运行正式入口时，在 `git worktree add` 和 `--freeze` 命令中使用上表的受审源码 SHA-256 提交。新的复现清单会使用该仓库格式的对象标识。 [复现命令](projects/generalized-score-centering/experiments/EXP-001/runs/RUN-001/verification/verification.md)
