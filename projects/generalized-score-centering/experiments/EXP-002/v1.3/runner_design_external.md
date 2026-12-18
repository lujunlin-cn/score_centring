# v1.3 runner / stats 外部适配草案

本文件记录静态适配结果。没有启动 0.6B 全量真机，也没有把草案当成 implementation audit 通过。

## 已完成

- code/job13.py 保留 v1.2 launcher 的 check、smoke、run 命令形状，以及 release、--name 参数。
- job13.planned_configuration() 固定 v1.3 的三个种子、每种子 8 题、8 条回答、1024 上限、D 模板、enable_thinking=False、151936 词表、FP32 Gram 和 C23 适配状态。
- job13 --dry-run 只生成可审计计划，不创建科学 row，也不加载模型。没有 release.json 时明确返回 UNPACKAGED_DEVELOPMENT_TREE。
- code/stats13.py 使用与 v1.2 相同的入口 summarize(rows, out, numerical_margin=None)，输出 groups.csv、costs.csv、metrics.csv、diagnostics.csv、sensitivity.csv、bootstrap.csv 和 summary.json。
- 统计器接受 v1.3 的 12×12 Gram 标签。方向为 L0、MC6 两复本、Ptail 两复本、C23 两复本、TOP32、DMC6 两复本和 DC23 两复本。主比较为 C23_vs_MC6。
- Bootstrap 固定为每种子 8 题、三种子等权、5000 次、NumPy PCG64 seed 20261217。

## 刻意未接入的位置

1. job13.run_development() 当前 fail-closed。不能直接调用 v1.2 worker12.run，因为 v1.2 使用旧种子、旧题目窗口、旧 phase 数量和旧 18-label Gram。
2. 尚无 input13.py。需要将 v1.3 固定输入、三个 [544,552) 等题目窗口、A32 snapshot 以及 dataset/tokenizer/model hashes 组织成独立 manifest。
3. 尚无 worker13.py / measure13.py。需要把 c23.make_row() 的 12-byte packet 接到行为 trace，并把 gradient_c23.decode_estimate() 接到 learner 侧的 MC6/C23 cotangent 构造。
4. stats13 中的 C23、MC6、Ptail、TOP32 和差分方向只在 Gram schema 层消费。没有任何本地 row 会被伪造或从 v1.2 结果转换。
5. C23 的 DMC6、DC23 只作为诊断能量和与 L0 的内积记录，不能被统计器解释成额外估计器或训练收益。
6. v1.3 需要新的 release.json、独立 implementation audit 和新的 execution freeze 后，才允许去掉 fail-closed。

## 待审查清单

- 核对 C23 包中的 S,K,T 与 MC6 的 S,K 是否同一主轨迹、同一辅助流和同一 96-bit 字节预算。
- 核对 row labels 与 12×12 Gram 的参数顺序，尤其是差分方向的符号。
- 为 stats13 增加覆盖不完整、全零奖励、零分母、Gram 非 PSD 和 bootstrap 索引摘要的单元测试。
- 在真实 0.6B 开发组上核对 C23/MC6 的梯度差、FP64 Gram、恢复重放和完整 payload hash。
- 只有独立审查通过后，才生成 v1.3 release 并允许 job13 run。

## 静态结论

当前代码提供了输入/输出边界和统计消费接口，不能声称 C23 已经完成 24 题全参数开发实验。真正的阻塞点是输入 manifest、worker/measure 接线、独立 audit 和 execution freeze。

## input13 境界

`code/input13.py` 只冻结三个八题窗口 `[544,552)`, `[552,560)`, `[560,568)`，并提供自哈希 manifest 校验。当前没有生成 `inputs_v13.json`，因此它不会读取或伪装复用 v1.2 输入。正式运行前必须由 GPT 审查该 manifest、模型/Tokenizer 哈希和题目重复检查。

`stats13.py` 现已补充 leave-one-seed 与 leave-one-group sensitivity 输出，空输入仍返回 PARTIAL，不会伪造完整区间。该统计代码仍未获得 GPT 的最终审查，也没有真实 row 可供计算。
