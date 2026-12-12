# Qwen3 原生后端预检

任务执行 COMPLETE，概率对齐 FAIL。两模型分别复现固定前缀 13 行与实际生成 8 行，HF eager 和 SDPA 共比较 84 行，均超过 2e-6。各行 Top-1 相同，重复同一整段前向的差值均为 0。见 [指标](metrics.csv)、[运行清单](run_manifest.json) 和 [算子对照与修复](../RUN-002/report.md)。

![固定前缀及真实生成的逐位置概率差](figures/position_errors.png)
