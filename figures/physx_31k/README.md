# 31k 学生策略跨物理引擎零样本测试

**更正：** 原 PhysX 评测的 30 m 并行场景间距小于 stairs.xml 约 68 m 的赛道长度，邻近场景发生碰撞几何重叠。[旧数据](invalid_overlap/)仅留作排查，不再用于性能对比。现过滤起点在 14 m 以后的普通阶梯碰撞盒（5 组共 670 个），检查旋转后包围盒不跨越单元边界，并确认所有试验位移小于 13 m。保留原有 Go2、控制器、物理参数及初态。以下使用修正后复测数据。

2026-12-14。先以 [31k 权重](../../models/model_31000.pt) 在原生 MuJoCo 和 Isaac Lab 3.0 的 isaacsim_physx 运行时测试，再导出 [ONNX](../../models/go2_31000.onnx) 并用 ONNX Runtime CPU 重跑。未训练、未微调。PhysX 使用 Isaac Sim 6.2 的 omni.physx 张量接口、CPU TGS 和自建 USD 场景，不是原训练任务的随机化回放。每个组合 50 次，合计 200 次。

[对比图](comparison.png) · [PDF](comparison.pdf) · [指标汇总](comparison.csv) · [同输入动作误差](parity.json)

| 逐次 CSV | 平面 RMSE (m/s) | 偏航 RMSE (rad/s) | 普通阶梯 | 陡坡 | 高台阶 | 达标 | 距离不足 | 倾倒 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [MuJoCo PyTorch](mujoco_torch.csv) | 0.07183 | 0.05738 | 5/5 | 5/5 | 3/5 | 13/15 | 1 | 1 |
| [PhysX PyTorch](physx_torch.csv) | 0.06096 | 0.05780 | 5/5 | 5/5 | 3/5 | 13/15 | 1 | 1 |
| [MuJoCo ONNX](mujoco_onnx.csv) | 0.07182 | 0.05687 | 5/5 | 5/5 | 4/5 | 14/15 | 0 | 1 |
| [PhysX ONNX](physx_onnx.csv) | 0.06066 | 0.05769 | 5/5 | 5/5 | 2/5 | 12/15 | 1 | 2 |

## 如何解读

四组平地各 35 次均保持直立。仅修正并行地形，31k 普通阶梯从 1/5 恢复至 5/5，陡坡从 3/5 恢复至 5/5。原先归因于跨引擎能力不足的结论撤回。无须为此调整 Go2 或重训。高台阶仍有失败，需要更大样本评估。

额外 100 次对照：保持修正后的 PhysX 场景不变，仅替换 PyTorch 学生权重。[37.5k](physx_37500_torch.csv) 普通阶梯、陡坡、高台阶为 5/5、5/5、1/5；[作者 82.5k](physx_ref_torch.csv) 为 2/5、5/5、5/5。作者策略与本地模型不是同一训练序列，不能将差别只归因于训练轮数。

固定引擎看格式，原始学生网络与 ONNX 在 503 个 MuJoCo、502 个 PhysX 的相同历史输入上，最大绝对动作差分别为 3.34e-6、5.54e-6。逐步数值接近不保证接触后的闭环轨迹相同。每个地形仅 5 组确定性初态，不能据此断言 ONNX 有系统性劣化。

## 协议

- 各用仓库内 MJCF / USD。PhysX 从 MJCF 已编译模型复制静态碰撞盒的尺寸、位置与四元数；设置地面和机器人摩擦系数 1、恢复系数 0、关节 armature 0.01，PhysX 禁用自碰撞。两边资产、接触模型、求解器并不严格等价。PhysX 同一场景中分开布置 50 个实例，MuJoCo 逐次运行。不是单纯替换求解器的消融。
- 物理步长 5 ms、控制 50 Hz、Kp=25、Kd=0.5、动作缩放 0.25，共用 Go2HV 力矩限幅，按关节名映射。初始高度 0.445 m，横向偏移 0、±0.06、±0.12 m，初始横向速度数值为偏移的两倍。
- 平地 7 组指令见 [evaluate.py](../evaluate.py)，每次 6 秒，剔除前 1 秒，平面 RMSE 为机身 xy 速度误差平方和均值开根。地形指令 +1 m/s，12 秒结束时 x ≥ 9 m 且机身倾角未超过 65 度算达标。原始轨迹 npz 每行依次为时间、机身 vx、vy、wz、世界相对 x、y、z、倾角（度）。
- 完整学生策略包含 MoE 编码器及共享 Actor，不含教师。输入 obs float32 [1,450]，按角速度、重力投影、指令、相对关节角、关节速度、上次动作分块，每块各保留 10 帧从旧到新，重置时补零；不要直接按帧展平。输出 actions float32 [1,12]。统计归一化未启用，传感器缩放、历史缓存和 PD 控制在图外。
- 本地定制场景诊断，不是 [RoboGauge](../../code/RoboGauge/README.md) 的正式评测，也不等同于真机验证。

## 复现

从 RSS2026 目录运行，输出会刷新本目录同名结果。

```bash
source ../go2-rl-lab-env/bin/activate
export PYTHONPATH="$PWD/go2_rl_lab/source/rsl_rl:$PWD/go2_rl_lab/source/go2_rl_lab"
export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib/python3.12/site-packages/nvidia/cuda_nvrtc/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
D=figures/physx_31k
python "$D/policy.py" torch
POLICY=torch python "$D/isaac_eval.py"
python "$D/policy.py" export
POLICY=onnx python "$D/isaac_eval.py"
python "$D/policy.py" onnx
python "$D/report.py"
CHECKPOINT=37500 POLICY=torch python "$D/isaac_eval.py"
CHECKPOINT=ref POLICY=torch python "$D/isaac_eval.py"
```
