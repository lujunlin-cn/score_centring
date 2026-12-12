# EXP-002 Base 双卡工程预检

2026-12-11 · 两种模型的预检运行退出码均为 0。正式实验处于 `DRAFT_FOR_HUMAN_APPROVAL`。

- 校验了两个模型目录的权重、tokenizer、config 与分片索引。0.8B 匹配官方修订 `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`，2B 匹配 `b1485b2fa6dfa1287294f269f5fb618e03d52d7c`。两套官方模板均可渲染。
- 两张 Ascend 910B2 各有 65,536 MiB HBM。同权重、同缓存解码路径，四个前缀的完整词表概率逐项一致。跨卡复制保持相同位值，FP32 行归一误差不超过 `9.54e-7`。同一整序列路径的概率亦逐项一致。单个诊断 token 的 raw 与 centered 全参数梯度相对 L2 差均为 0。
- 同权重下，缓存解码与整序列前向的最大单前缀 KL 在 0.8B 为 `0.0025772`，在 2B 为 `0.0024948`。v0.2 保留该对照，并测量相同整序列路径上的 checkpoint 差异。
- 采用 512 个提示 token 与 1,024 个响应 token 的固定工程样例，两种模型都完成完整词表前向、全参数反传及一次 FP32 master AdamW 更新。0.8B 更新了 18,966,125 个 BF16 参数元素，2B 更新了 55,129,293 个。各自选取一个参数张量，连同实际 AdamW 状态保存再载入，逐项一致。整模型和完整训练状态的续跑检查留到正式实现接入后。
- Reasoning Gym 固定源码归档 SHA-256 为 `f1aac4532dd45529c1c578c2c4548a844739bbb26f762a5586c088562547f324`。在纯数据虚拟环境用 `python -I` 运行，避免服务器 Ascend 的 `PYTHONPATH` 注入。`pip check` 通过，同一测试 seed 的三条样例重复生成一致。该环境使用 SymPy 1.14.0，依赖见 [data_dependencies.txt](data_dependencies.txt)。
- 模型工作目录为 `/root/work/filestorage/hajimi2026/workspaces/exp002-base-preflight.bdyoVG4G`。数据环境位于同级的 `exp002-data-preflight.GdqXuJvN/data-env`。预检时 `filestorage` 显示约 62 GiB 可用。Gated DeltaNet 运行于 PyTorch 回退实现，正式运行时长需按组样跑测定。

复现模型预检可从服务器工作目录运行以下命令，每次指定一个模型。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python3 -u exp002_base_preflight.py --model 0.8B --checkpoint-root /root/work/filestorage/hajimi2026/ckpt
python3 -u exp002_base_preflight.py --model 2B --checkpoint-root /root/work/filestorage/hajimi2026/ckpt
```

[执行日志](base_preflight.log) · [数据环境预检](base_data_preflight.log) · [v0.2 待批准稿](../spec_v0_2.md)
