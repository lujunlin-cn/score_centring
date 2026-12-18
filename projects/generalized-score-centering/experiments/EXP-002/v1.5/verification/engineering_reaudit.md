# Qwen3-1.7B A 臂工程包复审

2026-12-19 北京时间。独立 GPT 子线程，Windows CPU 复审，未参与实现或设备操作。审查对象为提交 `8ae5d2cff95366ee191d5b9025880e2c1c4c7e05` 的工程包和 [gate.sh](../engineering/gate.sh)。结论为 **PASS，范围限 author_smoke 的 first、resume、continuous 和 verify**。真机运行状态以六卡终态和实际封条为准。正式训练与固定轨迹风险测量需各自对应的实现审查和冻结。

## 构建与依赖

在仓库根用 Python 3.11、`-B` 运行 [构建器](../../v1.4/engineering/arm17/build_arm17.py) 的 `--check` 和 [CPU 套件](../../v1.4/engineering/arm17/test_arm17.py) 的 `-v`。9/9 通过，耗时 32.077 秒。另用 AST 读取独立脚本中的载荷，解码、解压并验证 13/13 个 Python 模块的归一化 LF 字节与指定提交完全一致。历史对照由两份冻结收据构成。

| 绑定项 | SHA-256 |
|---|---|
| 入口 gate.sh，LF | `af0f36e3c93cf327729587cbaf3dfde4c9fe57b0846aa704e8140b4448e8f604` |
| 独立可执行包，53,421 字节 | `2432d74ce918cf6959ef05c9b23b5b0fb3f1fa8867f0867940e0c64660615750` |
| 解压后的源文件映射，包含 previous.json | `78892f96a8aed14c039109c79b1fa26eaa0f4c323efd5501de4a33e1da0762af` |
| v1.1 RUN-002 的 release_6486504.tar.gz | `f05dd7545988571a98492b351e364839f827a749c81a0fd7d2ad4f65c690b46f` |
| 上游 release.json，185/185 项原始字节通过 | `76c83fe4c2c66cd63b2e502e386a20fb8db2878e26f2975152e3e61788527c4e` |
| 310 个参数张量对应的 SGD 状态 | `dac39182b931611decfdf5c58fa1f1c67a90451c8ea71244b5847c98a50797c9` |

本机工作树中的旧版 `checksum_manifest.json` 曾指向 `7daa518b…`。工程入口以表中包哈希和实际上传文件为准。上游提交为 `6486504be6e6849e3373296c0fe18f341bbba5e0`。上游发布件提供 runtime11、train11、policy 和数值内核，arm17 包另行提供 1.7B 的模型选择、卡对控制、快速学习器和恢复入口。显式调用 `load(NAME, ...)` 并传入 Qwen3-1.7B，输入是唯一的工程题。普通分数 A 的学习器在每对本地卡 1，固定采样器在本地卡 0。历史 six17a 和 restart17a 的 3 个种子、2 步共 6 份优化器状态均匹配独立重建的摘要。

## 修复复核

- 通过真实控制器的 CPU 夹具复现[上次审查](../../v1.4/engineering/arm17/engineering_review.md)的故障。在 step 2 的 `save` 前临时对所有 FP32 master 加 0.5，保留先前产生的轨迹及状态摘要。独立注入测试通过。控制器抛出 `digest differs`，留下 `stopped_controller.json`，记录 FAILED，未发布 `complete.json`。
- [state17.py](../../v1.4/engineering/arm17/state17.py) 在发布前、恢复时及终验时读取实际 A_000.pt，验证绑定、布局、参数数目、优化器、按名 FP32 和 BF16 摘要与 8 组各 4 条随机流末状态。正式大小走 310 个张量、1,720,574,976 个参数的布局核验。小张量测试单独核验学习率、随机状态、错误文件、未完成写入和连续滚动历史。
- [arm17.py](../../v1.4/engineering/arm17/arm17.py) 从第 1 步新进程恢复，重抽 8 组比对 token、概率、奖励、优势和 RNG，随后完成第 2 步。[report17.py](../../v1.4/engineering/arm17/report17.py) 对照独立连续进程的两步完整签名。每个种子至少需 1 个混合组，且 64 条随机流键不得重复。历史工程签名差异单列。
- gate.sh 先加载 Ascend 环境并检查 Python 3.12.13、torch 2.10.0+cpu、torch-npu 2.10.0、Transformers 5.5.4、veRL 0.9.1、NumPy 1.26.4，核对六张健康的 910B2 与可见卡集合。工程截止为北京时间 2026-12-19 10:33。该限制属于本次工程程序。

## 仍须注意

1. [six17.py](../../../EXP-003/engineering/ascend-pair/six17.py) 的 phase 将子进程非零退出折叠为通用 RuntimeError。上层可能把暂时性设备中断记为永久停止。该行为会拒绝继续，不能用于证明平台自动恢复有效。正式训练应保留子进程的失败分类，允许已识别的可恢复中断从最近完整封条重放，数值或完整性错误继续联停。
2. wrapper 校验设备集合，内层环境记录逻辑卡对。终验需逐次留存主机、物理可见顺序、实际版本和三个子进程的环境记录。集合比较本身仅证实六张卡一致。训练容器重调度时须用新尝试记录核对实际映射。
3. 本次 CPU 测试覆盖控制器事务和故障注入。BF16 设备投影、真实梯度与真机重放等价性由现场工程门禁裁定。独立训练入口应使用正式题表和独立的恢复根目录，不能将本次 smoke 的真实 SGD 步数计入正式更新。
