# EXP-002 v1.1 Protocol Freeze

2026-12-14 · TASK-034 · Human approved for engineering, formal dispatch pending separate run instruction.

研究者批准 TASK-033 的方案并指示实现、工程题真机计时与独立审查。依据本地提交 `b33ba865df21946da3e97302a61e61a68b2f78bd` 锁定以下文件，SHA-256 对工作树中的 UTF-8 LF 字节计算。

- [spec_v1_1.md](spec_v1_1.md) `f083e23cb9e9053b286ef89cf5ef48b8f3817703e69445634bc9f3df00148ae2`
- [training_job.md](training_job.md) `3cb8490ad49db10fb3ec303ff2ccd9b6cfb7d85786a5fc1c3a7898960b6fe7f0`
- [validation_plan.json](validation_plan.json) `24d57afd22a57cf63d5d2ee851b725454eb797154222161ed6f3470fe5ee7cf1`
- [budget.py](budget.py) `3a86e8ca0a2eb82630f5623314d90bde58276a43b22b85ce4e078b21c42ec7ff`
- [split_summary.json](split_summary.json) `071958703d7a6dcd91c97da9c495624113ddff440b73f3c68ec05774da59572b`
- [input_check.json](input_check.json) `0fb4839277db2bf4b63886a0d394e4970339a6687195bbe03b12bfae7dbd39d8`

按方案固定 H1–H5、主对比、20,000 题来源、D 提示及语义分区、训练配置与随机流、统计、阈值、联停和恢复。两档仅按独立工程题时间选择。test 中仅允许工程题与合成验收。正式冻结须绑定通过审查的代码、配置和部署清单。收到研究者开跑指令后从焕新训练任务提交。
