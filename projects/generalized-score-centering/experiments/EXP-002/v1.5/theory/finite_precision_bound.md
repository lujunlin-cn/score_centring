# 固定轨迹恒等式的有限精度误差界

本页给出把精确风险恒等式用于浮点记录时的最小误差条件。它不替代真机测量。

设精确梯度为 (M,C,G)，记录值为 \(\widehat M=M+e_M\)、\(\widehat C=C+e_C\)、\(\widehat G=G+e_G\)。记

\[
  \varepsilon_M=\|e_M\|,
  \quad \varepsilon_C=\|e_C\|,
  \quad \varepsilon_G=\|e_G\|,
  \quad B=\|M-G\|+\|C-G\|.
\]

由平方范数的差分不等式，记录的风险差满足

\[
\left|\bigl(\|\widehat M-\widehat G\|^2-\|\widehat C-\widehat G\|^2\bigr)
-\bigl(\|M-G\|^2-\|C-G\|^2\bigr)\right|
\le 2B(\varepsilon_M+\varepsilon_C+2\varepsilon_G)
 +(\varepsilon_M+\varepsilon_G)^2+(\varepsilon_C+\varepsilon_G)^2.
\]

因此，若预先给出独立的向量误差上界并且右侧小于目标风险差的置信下界，则浮点符号判定可继承精确判定。仅有概率行归一化误差或 Gram 内部残差，不能自动给出 (e_M,e_C,e_G) 的上界。实际实验必须单独保存反向路径误差收据，或把该判定标为未识别。

对条件恒等式中的 (23/24)，同样只可在计数残差的误差界已知时使用。支持随机性和尾部偏差不属于该误差项。
