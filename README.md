# MoE-CTS · RSS2026

Go2 四足机器人 MoE-CTS 复现。主线使用 Isaac Lab 3.0、Newton MJWarp 和 4096 个并行环境，保留原版 Isaac Gym 代码作为对照。

## reproduction-1

本分支收录 100K 训练结果、四套自训模型和 Go2 EDU 部署代码。100K 对应零起始编号的 `model_99999.pt`。

| 模型包 | RoboGauge Score | 固定地形达标（含追加初态） |
|---|---:|---:|
| [31K](models/31K/) | 0.6458 | 45/51 |
| [75K](models/75K/) | 0.6622 | 37/51 |
| [82.5K](models/82.5K/) | 0.6507 | 35/51 |
| [100K](models/100K/) | 0.6511 | 38/51 |

[ONNX 与部署配置](models/README.md) · [评测报告](figures/eval_100000/README.md) · [RoboGauge 对比](figures/RoboGauge/eval_100000/comparison.png)

[SDK2 双进程仿真](code/go2_dds_sim/README.md) · [Go2 EDU 部署副本](real/README.md) · [双平台手册](docs/GO2_EDU_SIM2REAL.md) · [SONIC 流程参考](docs/GO2_REAL_SONIC.md)

双进程仿真运行独立控制器。实机控制器和硬件保护仍待现场验证。历史评测脚本部分依赖原训练日志及作者参考模型。

![100K 收敛曲线](figures/eval_100000/01_convergence.png)

## 启动训练

按 [Go2 RL Lab 环境](go2_rl_lab/README.zh-CN.md) 安装依赖，在仓库根目录执行。脚本默认使用同级的 `go2-rl-lab-env` 或当前环境，可用 `GO2_ENV` 指定虚拟环境目录。GPU 编号按实际分配调整。

```bash
CUDA_VISIBLE_DEVICES=0 bash train.sh
```

默认任务 `go2-mixed-moe-cts`，无可视化，seed 0，100000 轮，每 500 轮保存。日志位于 `go2_rl_lab/logs/rsl_rl/rss_lab3_moe/`。从 41K 恢复并追加 59000 轮：

```bash
CUDA_VISIBLE_DEVICES=0 bash train.sh --resume --checkpoint "$PWD/models/model_41000.pt" --max_iterations 59000 --run_name resume_41k
```

## 模型和评测

| 轮次 | 训练检查点 | 学生推理 | RoboGauge Score | 非平地平均等级 |
|---|---|---|---:|---:|
| 31K | [model_31000.pt](models/model_31000.pt) | [TorchScript](models/go2_31k.pt) · [ONNX](models/go2_31000.onnx) | **0.6458** | **7.76** |
| 41K | [model_41000.pt](models/model_41000.pt) | [TorchScript](models/go2_41k.pt) | 0.6222 | 7.37 |

训练检查点包含优化器状态。TorchScript 接收 45 维单帧输入并维护历史，ONNX 接收按观测项分组的 450 维历史；二者都输出 12 维动作。在训练环境下执行 `python figures/evaluate.py` 可用两份 TorchScript 做本地 MuJoCo 测试，结果写入 `runs/mujoco/`。

### RoboGauge 对比

[评测源码与安装说明](RoboGauge-lab/README_zh.md) · [命令示例](RoboGauge-lab/CMD.md) · [许可证](RoboGauge-lab/LICENSE)

在独立的 RoboGauge 环境安装依赖后，从项目根目录执行以下命令复测 31K。将 `go2_31k` 两处替换为 `go2_41k` 即可复测 41K。

```bash
cd RoboGauge-lab
bash robogauge.sh --task-name go2_lab_1.3.1 --experiment-name go2_31k \
  --model-path "$PWD/../models/go2_31k.pt" --stress-benchmark \
  --stress-terrain-names flat wave slope_fd slope_bd stairs_fd stairs_bd obstacle \
  --seeds 0 1 2 --search-seeds 0 1 2 3 4 --num-processes 32 \
  --frictions 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0 --compress-logs --headless
```

使用 [RoboGauge 1.1.9](https://github.com/wty-yy/RoboGauge/tree/add2c7ee0185ea8fd93d242f86e1c8cac6e9913b) 的 `go2_lab_1.3.1`，7 个地形方向 × 9 档摩擦。评分不是通过率。41K 的平地得分上升，但正向阶梯从 0.7982 降至 0.6587。

[63 组对比 CSV](figures/RoboGauge/eval_41000/results.csv) · [31K 评分](figures/RoboGauge/stress_benchmark_results.yaml) · [41K 评分](figures/RoboGauge/eval_41000/stress_benchmark_results.yaml)

![RoboGauge 31K 与 41K](figures/RoboGauge/eval_41000/comparison.png)

### 31K 跨引擎测试

以下为本地零样本实验，不计入上方 RoboGauge 分数。修正并行地形重叠后，PyTorch 在 MuJoCo 和 PhysX 均达标 13/15。每种地形仅 5 组初态。[分项结果](figures/physx_31k/comparison.csv)

![31K 跨引擎测试](figures/physx_31k/comparison.png)

### 训练过程

[18.5K](figures/README.md) · [20K](figures/eval_20000/README.md) · [22K](figures/eval_22000/README.md) · [31.5K 阶段报告](figures/eval_31500/README.md)

![训练至 31.8K 的收敛曲线](figures/eval_31500/01_convergence.png)

[新版复现手册](docs/ISAACLAB3.md) · [原版对照手册](docs/REPRODUCTION.md) · [论文代码](code/README.md)

代码及资产保留各子目录的原始许可证。未包含论文 PDF、服务器配置、训练日志、测试目录和作者 82.5K 权重。
