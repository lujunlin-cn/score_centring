# EXP-002 v0.4 RUN-001

2026-12-13 10:48 北京时间，整体 `PARTIAL`，正式训练 0/6。两节点共享输出位于 `/root/work/filestorage/ckpt/exp002-v04`。题库、后训练权重和分区见[部署记录](../../report.md)，研究假设及门禁见[冻结协议](../../spec_v0_4.md)。

## 真机记录

首轮 `run001-g01` 在三步梯度对照停止。两模型相对差分别为 0.018357 和 1.533389。独立逐位置 VJP 与整段 BF16 归约的对照见[原始失败审查](gradient_audit.md)及[复审](reduction_review.md)。首轮现场见[原始归档](run001-g01.tar.gz)。

第二轮 `run001-g02` 使用提交 `8fb620fb77d31c1fe48c4ee0c00c74576f708cdf`，每段保留完整因果历史，至多四段全参数梯度以 FP32 累加。两模型共 32 项概率对照均通过。最大坐标差、TV、KL 均为 0，最大行归一误差 4.6199696979165594e-7，阈值 2e-6。八步前缀对照相对误差在 0.6B A、B 和 1.7B A 上分别为 0.01476959、0.01478718、0.00993714，阈值 0.015625。两模型 1024 token 前向在 batch 8、4、2 均耗尽显存，按协议回退到 1。1.7B A 满长反向通过，310 个张量共 1,720,574,976 个参数，梯度范数 4233.454，峰值 54,951,786,496 字节。0.6B A 满长反向通过，310 个张量共 596,049,920 个参数，梯度范数 6094.602。0.6B B、奖励、恢复和六条件统计待实测。

## 自动接续

主节点预检作业 `j-f5f02d82a8bb0ec4b9535cd622fa`，Worker PID `1035`。主节点接续作业 `j-44345dc5b1b94b1485a6455b13d2`，Worker PID `1514`。两端均已记录 `WAITING`。脚本校验主机、发布摘要和共享预检实例，根清单通过后启动正式入口。正式入口复核原始证据和环境，按 `[2026121102,2026121103,2026121104]` 顺序先执行 0.6B A/B，验收后移交 1.7B A。详见[接续脚本](continue_g02.py)及[独立复审](formal_rereview.md)。

候选正式提交 `0e60d216c2cde72390a922584053987f519a4cbb`，GitHub 对应提交 `8707b487f7379a87b2cd5fad7326ffa093c4e14ff01b19c148bf0e0a7d09d373`。首次导出触发 CRLF 转换，缺少单机配置和测试快照，[9 项测试报错](formal_release_0e60d21.log)。修正导出后逐个核对 Git 原始对象，[发布包 33 项通过](formal_release_0e60d21_lf.log)，[真机复核 35 个运行文件及梯度证据](deploy_0e60d21.log)。备用平铺 KV 实现另有一项回归，128 token 反向峰值下降 40.7%，8、35 token 略升。采用平铺版需另行执行四阶段预检。[显存探针](memory-probe/index.json)

部署包 SHA-256 为 `1325313439277228c1ac45587656a5f1296cd7c862c198bacb10e82599c5617d`，[发布清单](release_0e60d21.json) 的 SHA-256 为 `f4c4b0c344cefbeb518f0b640f2d7a24b49e64c1ab8e17ad0555165df6027bca`。从仓库根目录查询双机进度。

```powershell
hx exec --profile gsc-2x4 --timeout 90 --file projects/generalized-score-centering/experiments/EXP-002/v0.4/runs/RUN-001/progress.py -- run001-g02
```
