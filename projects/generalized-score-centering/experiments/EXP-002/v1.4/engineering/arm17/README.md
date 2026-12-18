# EXP-002 v1.4 · Qwen3-1.7B A 臂工程包

本目录实现三对 910B2 的单机 Qwen3-1.7B 普通分数 A 臂工程门禁。每个逻辑设备对把固定采样器放在本地卡 0，把一个全参数 A learner 放在本地卡 1。工程题固定为 author_smoke[0]，每步 8 组、每组 8 条回答。first 提交第 1 步，resume 从第 1 步封条恢复并提交第 2 步，continuous 在新进程中连续运行两步作为对照。

正式 A32 训练尚未包含在本包中。protocol_draft.md 只记录待研究者批准的方案，任何正式提交都需要新的执行冻结。

## 本地检查

在仓库根目录执行。

    py -3.11 -B projects/generalized-score-centering/experiments/EXP-002/v1.4/engineering/arm17/build_arm17.py --check
    py -3.11 -B projects/generalized-score-centering/experiments/EXP-002/v1.4/engineering/arm17/test_arm17.py -v

本地套件只使用 CPU 小张量和已归档的 2026-12-16 工程轨迹，不启动 hx、真机或正式训练。它覆盖源包摘要、截止时间、原始轨迹复算、恒奖全零更新、写盘中断、32 步保留、设备绑定和连续/恢复流程。

## 远端入口

build_arm17.py --output 生成单个可执行脚本。脚本本身没有 hx 提交逻辑。由主程将该文件上传到已批准实例，再按相同 run_id 和绝对截止时间分别运行。

    python3 -B arm17_bundle.py gsc-arm17-<id> --phase all --deadline 2026-12-19T10:33:00+08:00

可重入阶段为 first、resume、continuous 和 verify。同一 run_id 的绝对截止时间和源包摘要不可改变。工程结果写入 /root/work/filestorage/ckpt/exp002-v14-arm17/<run_id>/，每个阶段保留 run_manifest.json、metrics.csv、report.md、日志和 A 检查点。失败尝试目录不覆盖旧记录。

## 依赖

远端使用已核验的 gsc11-six-6486504be6 发布件，发布件摘要为 76c83fe4c2c66cd63b2e502e386a20fb8db2878e26f2975152e3e61788527c4e。工程脚本复用 EXP-003 的原子检查点、1.7B fast learner 和 2026-12-16 的恢复验证入口。远端运行前仍由 probe.initialize 检查发布件代码摘要、模型、数据、NPU 数量和本地逻辑映射。

正式运行需要保留真实物理卡表、镜像包版本、启动命令、权重和数据端 SHA-256。没有这些收据时，工程状态只能记录为 PARTIAL。

checksum_manifest.json 固定当前代码、协议草案、题表和历史工程回执的 SHA-256。question_table.json 和 question_schedule.csv 保存正式题表的完整 ID 与逐步顺序。它们是本地打包和主程远端复核的输入，不代表正式训练执行冻结。
