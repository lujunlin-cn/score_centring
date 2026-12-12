# EXP-003 v0.1 预检 · Qwen3 Dense 概率对齐

2026-12-12，Human 指定使用已上传的两份 Qwen3 Base 检查移除 GDN 后的偏差。范围为前向诊断。EXP-002 v0.2 的正式配置、训练与原始记录独立保留。

- 对照旧版 `diagnose_vllm_teacher_forced.py` 和 `smoke_vllm_hf_cached_alignment.py`。沿用相同消息、固定续写、逐前缀种子和 8 token 生成种子。各自使用权重目录配套的 tokenizer 和模板，记录实际输入 ID。跨模型只作描述性比较。
- 两卡 910B2，vLLM-Ascend 使用逻辑卡 0，HF 使用逻辑卡 1。单序列、关闭前缀缓存，BF16 前向，FP32 概率。分别比较 HF eager 和 SDPA。同一模型的两种 HF 后端共用同一份 vLLM 行。每个位置都对比 vLLM、HF 增量、HF 同前缀重算、HF 一次整段前向，另核对同路径重复前向。
- 主指标为固定前缀 vLLM 对 HF 同前缀重算、实际生成 vLLM 对 HF 整段前向的全词表最大概率绝对差。沿用 2e-6 上限，单个位置超限即该项失败。独立记录归一化误差。保留失败测量，完成预定的独立对照。模型哈希、维度、词表覆盖、有限值、采样项或概率行和校验出错时中止。
- 对每行采样分布 q 和参考分布 p，统计 TV、KL(q||p)、Top-1 和目标 token 概率。词表 logit 空间的原始 Score 为 e_A-p，A 服从 q。其均值为 q-p，平方偏差为 ||q-p||²，协方差迹为 1-||q||²。用 FP64 归一化计算这些描述量。按位置等权汇总，报告范围限于给定前缀及模型，完整模型参数梯度方差与训练收益另需实验。
- 复用 Git `89cf18d547182ad7e5e3663d6b7d337733beff1d` 中 EXP-002 的 `optimization/code/{sitecustomize,vllm_probability_capture}.py`。从仓库导出两文件，与本目录的 `code/` 内容置于同一空目录，执行 `bash run.sh`。新运行使用独立目录。

## 真机脚本快照

2026-12-12 从焕新取回 [脚本包](server_scripts_20261212.tar.gz)，SHA-256 为 `0f20013e4b99ba14c41244ca727c7617893229df5907cd2ded9048e909114447`。6 个工作目录共 25 份脚本均通过各次运行的 `code.sha256` 核对，包含早期失败尝试。

在同一空目录解包，先进入 `exp003-dense-20261212-01` 运行 `bash run.sh`，再进入同级的 `exp003-replay-20261212-01` 运行 `bash launch.sh final`。需要两份原始权重及 [运行清单](runs/RUN-002/run_manifest.json) 记录的昇腾环境。默认入口位于 [alignment](alignment/)。
