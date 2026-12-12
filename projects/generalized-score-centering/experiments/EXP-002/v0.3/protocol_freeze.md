# EXP-002 v0.3 Protocol Freeze

Human 于 2026-12-12（Asia/Shanghai）指示按第 3 至 12 节执行，全部门禁通过后自动启动。基线 `78500a38f710369f3364a1f1a1d7a8e77af31b97`，GitHub `ce62c32ab3bfd6636c321c07822f2381a9e679b959add16398da1bd693be0d87`。版本继承顺序为 Human 原文、本版具体约定、v0.2、v0.1。文件按原始字节校验。

| 文件 | SHA-256 |
|---|---|
| [要求](requirements.txt) | `269e5692e1fe22018adef450133f06be0ee3028e462553131cd4927d44226cea` |
| [协议](spec_v0_3.md) | `fdd0ff6264429891f89ac75f8a1f868c2c8a9007878845dfa54496271f6e0710` |
| 候选缓存 `exp002-countdown-v0.2/dataset_manifest.json` | `7344da33d489d747fe17a4cbdd4309854388279517f446e73b2778a0cfd2ca1a` |

预检与正式样本分开。单模型奖励门槛为 256 条中至少 13 条正确且 32 组中至少 7 组混合。仅一次格式修复机会。代码审查、硬件和全部预检通过后另行冻结可执行提交、实际环境、命令、随机数与数据清单。原 v0.2 的记录独立保存。
