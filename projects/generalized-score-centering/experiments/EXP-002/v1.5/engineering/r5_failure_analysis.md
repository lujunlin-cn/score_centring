# R5 平台启动失败分析

日期：2026-12-19

## 现场

- 任务：`gsc-v15-17b-a32-r5`
- 任务状态：FAILED
- 运行时长：00:00:00
- 实例：`dt-aad783a3d5594f5fbb435028cd8ce25e-0`
- 训练代码未进入 Python 入口，未占用有效训练时长。

## 原始错误

平台日志：

```text
/bin/bash: -c: line 2: syntax error near unexpected token `;&'
/bin/bash: -c: line 1: /usr/sbin/sshd: No such file or directory
/bin/bash: -c: line 2: `cd /root/work/hajimi2026/releases/gsc-v15-r5 &amp;&amp; bash launch_r5.sh 698582a5a66930a22d501f7a8ccabfb9ed3cb21c5d3f810755ef54372ea5fe5a'
```

这是平台表单对 `&&` 的 HTML 转义问题，不是 R5 代码或模型故障。R5 任务保留为失败现场，不覆盖其配置和日志。

## 修复

R6 使用单一绝对路径命令，避免 shell 连接符：

```text
bash /root/work/hajimi2026/releases/gsc-v15-r5/launch_r5.sh 698582a5a66930a22d501f7a8ccabfb9ed3cb21c5d3f810755ef54372ea5fe5a
```

资源、镜像、优先级、断点续训和重试上限保持冻结值。R6 已提交，当前等待资源分配。只有 R6 首步 preflight、首个 checkpoint 和恢复收据通过后，才把它视为正式训练开始。
