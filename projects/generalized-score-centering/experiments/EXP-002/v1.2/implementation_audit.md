# EXP-002 v1.2 固定快照恢复实验实现审查

IMPLEMENTATION_PASS

2026 年 12 月 16 日北京时间 · TASK-047 · 由单独分配的 GPT-6 Codex 审查者执行。审查范围为本机只读源码、原始输入、测试及发布包。实现与冻结的统计问题相符。此结论适用于下列提交，真机工程题、执行冻结与正式结果审查各有独立收据。

## 版本和文件

- [冻结协议](protocol_freeze.md)提交为 `d6de15584924a181fb001d13275bf0e1dd4ac1de`。实现提交为 `5452b2e47ec991d89fd3345431a3718840ab943f`。
- 由该提交用 [打包程序](code/package12.py) 在内存中构建发布包，逐个读回成员并重算所有源文件摘要，编译包内 Python 源码通过。含清单共 187 个文件，532,886 字节。归档 SHA-256 为 `bc7e31fe728d0b9b2b251a0f121e1a3c1dcb6894183ce8a237d605b98a62906e`，release.json SHA-256 为 `bb070322973bcffa77a0c35cd42a1f667134133286d5e09495a71544fd54e8cc`。
- 此审查文件由正式启动命令单独绑定到执行冻结。以下文件摘要为本次复测所用版本。

| 文件 | SHA-256 |
|---|---|
| [protocol_freeze.md](protocol_freeze.md) | `bac0ccfa2d61af2bb9167e3ea083fea450330d8415ffc64079ae0d41291fcfff` |
| [inputs.json](inputs.json) | `754355bea0df35d6bb5eb90d0e9ad3e50fb2dc77ea3fc5e214216168848c80ce` |
| [launch.sh](launch.sh) | `6562dc455e9d6727f05fa6779860931d05a45ec5d0c07accc663c6d9f7023e01` |
| [estimators12.py](code/estimators12.py) | `59447b3f759b97e41a85f952a2cfc3ed401f91c8587cdd609828b2522cf1ed17` |
| [input12.py](code/input12.py) | `45bd20ff927df0a4a2060665acd5ab815ee8a47a49a8a7944ea4558e3e40d9d3` |
| [job12.py](code/job12.py) | `67a95200806aa507444c32f9fc74214259592fef5eac46beb384a2704804ebb0` |
| [measure12.py](code/measure12.py) | `992ca19cbe8ee0c92c1256cf792a22caca2104e0ab98a9969d2cea8ace533036` |
| [package12.py](code/package12.py) | `fa7c83db6a6ed5602822206e2d47746dcfd4c09d34d3449afa2b16864d597cf5` |
| [stats12.py](code/stats12.py) | `3a11e37fcac1fa14e91e776116b9adfff528623dcb1f6e7e3bf7dc1c0f6dac42` |
| [test_estimators12.py](code/test_estimators12.py) | `c81a593424f22c062b2da77425278216c0278e4d5b34868ff476b6b689632f46` |
| [test_input12.py](code/test_input12.py) | `34caf1e986c7bd9069bac88c4bf4c88d7019d658070b7764e23891a6a44e3b84` |
| [test_measure12.py](code/test_measure12.py) | `aff44998f1160acc125c1f9a6853bc8c4e9016084bc45e602428d1768aaa3a3d` |
| [test_stats12.py](code/test_stats12.py) | `9a8f568cadd142ca0428933cf8ff7bd01bf5fa7b59ecb554e94c8c6983d029ad` |
| [test_worker12.py](code/test_worker12.py) | `f11bf44a8f402260eb0c69bfe88db80914e268c8007bacb54fd9f6ca5cf40680` |
| [worker12.py](code/worker12.py) | `cb440d6d5cbf40c15ae931311ed9c106e7ce7cfb275a0b42b2bf84fbbb3e359d` |

## 主要路径与独立核验

1. 本地由 D 盘原始归档和固定题库重建输入清单，验证三个种子各 32 步的提交链和三份 A32 文件，逐份核验 FP32 主参数、BF16 投影和 SGD 状态。清单规范化 SHA-256 为 `9d99b36d10757d6f219d9933ef9bf5a2f4871fd8c1659ba0f05fe7c55ed7ac7b`。校准 24 题按序取自零基 [416,440)，确认 96 题取自 [448,544)，三个种子分别分得 8 和 32 题。121 道含工程题的语义 ID 和数字多重集均互异。原有题号、四个微批和初始采样器的 v1.0/probe 版本键可照原逻辑重放。辅助流独立以阶段、种子、题目、主日志、复本、用途及去除 padding 后的全组位置派生。
2. [采样及计费](code/estimators12.py) 用 FP32 原始 multinomial 输入的 FP64 行和，保留两侧行和误差、零概率、时钟摘要、并列和赢家一致性。复核中发现不同 NumPy 求和顺序在 151,936 个动作时可差一个 FP64 末位。当前 [反向实现](code/measure12.py) 直接复用两侧已存行和。每个复本内 MC、P、G、J 与两档时钟码字共用首个行为赢家。P 与 MC 的误差方向一致，P 的载荷另计。Ptail 和 TOP32 保留各自头部概率，按掩码后的学习器尾部实际质量分摊。每题 MC24、MC32 依全部有效位置数作独立排列，逐题合包后验证 18 位字段及尾填充。
3. 独立从字节、公开流和已知概率重建候选中心。用 151,936、39、33 个动作及 8、129、37 个位置，两份复本、十种辅助回复共核对 3,480 组。输入包含同律、平分头部、零概率与极小尾。按显式 softmax 分数表计算的误差系数与 FP32 输出最大绝对差分别为 2.94×10⁻⁸、5.85×10⁻⁸、5.86×10⁻⁸。所有 P 的采中概率与编号、TOP32 的有序编号及精确质量、每个时钟码、MC 合包编号均与重建相符。
4. 正式混合组按 L0 及误差共 18 个向量，工程题增加直接 MC 和 G 各一份。使用实际采样行，候选减参考的系数含 $(\sum a-1)p$，相同动作可累加。四个微批各沿完整因果历史反向，两设备按参数求和后做 FP64 内积。独立用带累积历史的双矩阵线性模型，八条长度为 2、3、29、2、6、17、5、49 的回答，共 113 个有效位置。显式倒序累加出 Jacobian，核对 20 个方向，梯度整体相对 L2 差为 8.86×10⁻⁸，Gram 最大绝对差除参考最大绝对元为 1.67×10⁻⁸。同一批已累积向量以 math.fsum 逐项复算内积，最大绝对差 9.10×10⁻¹³。系数相对零和残差至多 5.00×10⁻¹⁶。恒奖正式题保留真实轨迹、辅助消息和账单，Gram 严格为零。工程题才可在恒奖时用单正例测试反向，原奖励留存。
5. [统计实现](code/stats12.py) 用每份误差的平方均值、交叉内积及半差平方，保留偏差平方的负估计。逐种子等题、跨种子等权后取比。用 PCG64(20261216) 按重抽、种子、题号复算 5,000 个合成主终点，独立标量求和与向量化实现最大差 8.89×10⁻¹⁶。索引小端 int64 摘要为 `6af39af1a6f1a9568ad0fd04eab5fed220353659aac9f0cac7e7d15841214c27`。已检查删题、删种子、确认缺失、分母为零、混合组不足及有效重抽门槛。区间上端低于 5% 且覆盖零时，BELOW_TARGET 仅表示实用幅度未达，方向仍待判。
6. [运行与恢复](code/worker12.py) 按题先保留轨迹和辅助文件，在完整核验后发布不可变行记录。恢复时重查所有已有行及载荷，重放最后提交题，核对主轨迹与辅助流后续接。三个种子的校准封条共同到齐才进入确认。已复核缺口、异物、主轨迹或载荷改动、跨种子校准变动和中止的本机故障注入测试。[入口](launch.sh) 与 [控制器](code/job12.py) 绑定六卡、设备对、锁、发布摘要、审查文件、工程题收据、执行冻结及 Unix 截止值 1797464487，对应北京时间 2026 年 12 月 17 日 07:41:27。

## 执行及结果核查边界

- 正式入口要求相同发布清单的第一对真机 author_smoke 记录、20 维工程 Gram、参考线性检查、完成封条和边界重放凭据。该门禁由控制器在正式启动前执行。本机复核覆盖 CPU 和静态路径，实际昇腾实现、两设备一致性、峰值、耗时及重启后跨设备确定性由工程与运行记录核实。
- 数值检查中原始行和偏差上限 2×10⁻⁶，FP64 系数归一残差上限 10⁻¹²。工程题只对第一复本的 MC 与 G 比较直接梯度差和误差梯度。0.005 是归一化主差预警值。工程题的差异无法单独界定全部正式题、删一和重抽区间的数值误差。默认数值审查待决，只有误差敏感性复核支持后才解释最终判据。
- L0 按每个有效位置 151,936 个 FP32 值核算整行等效载荷。其余接口实际序列化，按单复本报告。共享计算的分项时间和本机消息字节只能支持相应口径，同墙钟收益须另有独立计时证据。若触及期限，以完整提交行重建覆盖数及 PARTIAL 报告，保留中断现场。正式归档还须有运行清单、原始指标、报告、日志和图及独立结果审查。

## 本机复核入口

Windows，Python 3.11.9，NumPy 2.3.1，PyTorch 2.5.1+cu121 的 CPU 路径。实现提交下 29 项仓内测试全部通过。另有上文的独立代数及内存打包复算。

~~~powershell
py -3.11 -B projects/generalized-score-centering/experiments/EXP-002/v1.2/code/input12.py --archive-root D:/Score_centring/exp002-v11 --check
py -3.11 -B -m unittest discover -s projects/generalized-score-centering/experiments/EXP-002/v1.2/code -p 'test_*12.py' -v
~~~
