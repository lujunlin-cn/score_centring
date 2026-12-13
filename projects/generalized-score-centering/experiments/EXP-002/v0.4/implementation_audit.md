# EXP-002 v0.4 独立实现审查

2026-12-13（北京时间）。GPT 以 `9369130` 为基线审查后训练模型、输入归档、解压布局及单机八卡和双机各四卡预检增量。按原始字节复算 v0.4 协议、继承协议及 v0.3 输入包的 SHA-256，三项均与冻结记录一致。[协议](spec_v0_4.md) · [冻结记录](protocol_freeze.md)

**本地审查通过，部署路径由两端实测确认。** 构建日志记录的中间目录为 `/root/work/filestorage/hajimi2026/exp002-countdown-v0.4`。两套预检均从 `/root/work/filestorage/datasets/exp002-countdown-v0.4/data` 直接核验分区，再把运行目录下的 `data` 链接到此处。部署验收应以两节点对目标目录的读取及清单校验为准。协议代码根为 `/root/work/hajimi2026`，预检结果默认写入共享盘 `ckpt/exp002-v04/workspaces`。[构建日志](logs/countdown_stdout.log) · [入口准备](code/preflight_8card.py)

## 核验证据

- **解压清单。** 逐项对照 ZIP 解压日志与清单，文件总数、各根目录计数之和及 CRC 和长度校验通过数一致。`datasets` 共 223,347 个文件、51,524,698,460 字节，`benchmarks` 共 14,352 个文件、27,605,987,416 字节。计数仅覆盖两份原始 ZIP 的解压内容。脚本先在临时目录解压，逐文件读至末尾核对 CRC 和长度，检查源文件状态后发布目录。[解压脚本](prepare_assets.py) · [数据清单](verification/datasets_inventory.json) · [评测清单](verification/benchmarks_inventory.json)
- **模型。** 目录整理日志记录共享盘 `models` 下的 8 个模型。两套入口选用 `Qwen3-0.6B` 和 `Qwen3-1.7B`，对应路径及 7 项和 9 项文件摘要均与归档 `weights.json` 一致。日志记录 0.6B 单文件包含 311 个张量，1.7B 两个分片分别包含 310 个和 1 个张量。采集脚本逐片核对索引键，预检复查分片集合、索引和文件哈希。恢复元数据保存全套初始文件摘要。缺片与篡改样例均按预期被拒绝。[采集脚本](prepare_models.py) · [模型日志](logs/models_stdout.log) · [哈希基准](code/model_pins.json) · [权重清单](verification/weights.json) · [恢复代码](code/recovery_gate.py)
- **输入。** 独立核验 `verified_posttrained.tar.gz` 及其 4 份清单和 10 份 JSONL。训练、验证、测试及 VCPO 对照与 v0.3 逐字节相同。复跑 `verify_archive.py` 通过 22,000 道题、44,000 条证明和参考答案、分区顺序及 VCPO 检查。逐行检查两模型各 22,000 个渲染序列，长度 71 至 85，所有 ID 在词表范围内。两个 tokenizer 的首个 EOS 均为 `151645`。[输入哈希](code/input_pins.json) · [生成与校验](code/build_data.py) · [归档复核](code/verify_archive.py)
- **调度。** 两个 Python 入口的 `--plan` 均通过。双机节点 0、1 分别运行 0.6B、1.7B，每机使用本地逻辑卡对 `0,1` 和 `2,3`。Windows Python 3.11 独立复跑 `unittest discover -s code -p 'test_*.py' -v` 共 23 项全部通过，含双进程合成工作负载、失败传播、单机四阶段及 CPU 恢复。[双机配置](device_plan_2x4.json) · [单机配置](device_plan_8card.json) · [后训练输入测试](code/test_posttrained.py)

本轮对模型二进制和两份原始 ZIP 的判断依据是采集脚本、归档摘要及解压日志。两节点实物检测、共享盘可见性、NPU 实际加载与四阶段门禁分别以对应运行记录为准。正式实验另需 Execution Freeze。
