# arm17 工程交接说明

状态为 IN_REVIEW。此包只完成工程门禁和正式协议草案，未执行远端训练。

## 输入和依赖

- Python 3.12.13、PyTorch 2.10.0、torch-npu 2.10.0、Transformers 5.5.4、veRL 0.9.1。
- 已核验发布件 gsc11-six-6486504be6，SHA-256 为 76c83fe4c2c66cd63b2e502e386a20fb8db2878e26f2975152e3e61788527c4e。
- Qwen3-1.7B 和 exp002-countdown-v0.6/data 的输入清单由发布件与远端绝对路径分别核验。
- EXP-003 的 checkpoints.py、learner_state.py、policy_storage.py、model_layout.py、paired_step.py、fast_learner.py、resume17.py 和 six17.py 复用既有实现。

## 入口

build_arm17.py --check 只打包和编译检查。build_arm17.py --output <file> 输出无 hx 依赖的单文件脚本。远端脚本参数为 <run_id> --phase {first,resume,continuous,verify,all} --deadline <ISO 8601 with offset>。

first、resume 和 continuous 三阶段均按三对逻辑卡并发。每个子进程的环境变量由 six17.phase 设置 GSC_ACCEPT17_SLOT、ASCEND_RT_VISIBLE_DEVICES、EXP002_PAIR 和 GSC_OPT_SMALL_PAGES。A learner 固定在每对的本地设备 1，采样器固定在本地设备 0。

## 持久化

重启状态位于 /root/work/filestorage/ckpt/exp002-v14-arm17/<run_id>/restarted/seeds/<seed>/。A 检查点使用现有原子目录、父摘要、布局摘要、A_000.pt SHA-256、RNG、优化器和 head_*.json。report17.py 在 CPU 上重算阶段摘要、连续/恢复签名和最终报告。

## 本地证据

test_arm17.py 的 7 项测试覆盖源包摘要、截止时间、历史轨迹签名、恒奖零更新、写盘中断和 32 步保留、私有设备映射、连续与恢复控制器。EXP-002/v1.1/check_split.py --check 通过，768 个正式题表 ID 与冻结摘要一致。

远端依赖、镜像、六卡、模型、数据挂载和剩余磁盘必须由主程在执行冻结中重新登记。任何依赖或物理设备差异都应使本工程运行停在 PARTIAL。
