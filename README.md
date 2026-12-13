# MoE-CTS · RSS2026

Go2 四足机器人 MoE-CTS 复现。主线使用 Isaac Lab 3.0、Newton MJWarp 和 4096 个并行环境，保留原版 Isaac Gym 代码作为对照。

- [新版训练与复现](docs/ISAACLAB3.md) · [Go2 RL Lab 环境](go2_rl_lab/README.zh-CN.md)
- [原版对照手册](docs/REPRODUCTION.md) · [论文代码](code/README.md)
- MuJoCo 评测：[18.5k](figures/README.md) · [20k](figures/eval_20000/README.md) · [22k](figures/eval_22000/README.md)

![训练曲线](figures/eval_22000/01_convergence.png)

此仓库为工作树快照，代码和资产的原始许可证见各子目录。未包含论文 PDF、服务器配置、训练日志、测试目录或模型权重。已有评测图表可直接查看；重跑评测需自行准备训练输出和参考策略，路径见 [evaluate.py](figures/evaluate.py)。结果为本地诊断，不是官方 RoboGauge 得分。
