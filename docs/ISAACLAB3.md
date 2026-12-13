# Isaac Lab 3.0 迁移复现：Go2 MoE-CTS

目标：在现有 `lab3.0` 分支（检查时 HEAD 为 `6c95d9f`）从零训练 `go2-mixed-moe-cts`，再用新版 RoboGauge 测试。依据[新版仓库说明](../go2_rl_lab/README.zh-CN.md)和[训练入口](../go2_rl_lab/scripts/rsl_rl/train.py)。[原版手册](REPRODUCTION.md)用于论文对照，不需要安装 Isaac Gym。

## 1. 本地权重与环境

作者的 82.5k TorchScript 策略需自行放入 `deploy/deploy_mujoco/exported/`。文件名中的 resume 是实验名的一部分。该模型自带历史缓存，适合推理，不含恢复训练所需的完整状态。未发现本地 `model_*.pt`。可查[作者发布目录](https://huggingface.co/wty-yy/go2_rl_gym_data/tree/main/go2_rl_lab/2026-10-13_15-35-09_mixed1.3.2resume_82.5k_0.6929)，未核实是否提供完整训练状态。

以下用 Bash，同一终端运行；换终端先重做本节。优先加载仓库内的 RSL-RL，避免误用环境自带的通用版本。

```bash
export ROOT="$PWD"
cd "$ROOT/go2_rl_lab"
source "$ROOT/../go2-rl-lab-env/bin/activate"
export PYTHONPATH="$PWD/source/go2_rl_lab:$PWD/source/rsl_rl${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib/python3.12/site-packages/nvidia/cuda_nvrtc/lib:${LD_LIBRARY_PATH:-}"
nvidia-smi
# 按调度分配选择 GPU；已有 CUDA_VISIBLE_DEVICES 时保留原配置
python scripts/utils/list_envs.py
python - <<'PY'
import torch, warp
print(torch.__version__, torch.version.cuda, torch.cuda.is_available())
warp.init()
p = torch.jit.load("deploy/deploy_mujoco/exported/mixed1.3.2resume_82.5k_0.6929.pt", map_location="cpu").eval()
with torch.inference_mode():
    p.reset()
    a = p(torch.zeros(1, 45))
    assert a.shape == (1, 12) and torch.isfinite(a).all()
    print("policy OK", a.shape)
PY
```

本机检查：Python 3.12、torch 2.11.0+cu128、Isaac Lab 3.0.0、Isaac Sim 6.2.0.0。CUDA 可用，Warp 可初始化，任务可列出，策略前向通过。驱动 570.86.10 下完整仿真尚未验证。

## 2. 先验证训练与保存

如服务器使用 `trainreg`，请依照管理员要求完成授权登记。下方命令以该启动器为例。

首次运行需本人阅读终端给出的 NVIDIA Omniverse Kit 许可并决定是否同意。仅在同意后按提示输入 Yes。此前试跑停在 EULA，未进入训练循环。不要直接提交后台长任务。

```bash
EXP="$PWD/tests/upgrade_isaaclab_3_ea/rss_moe"
mkdir -p "$EXP"
train=(trainreg run -- python -u scripts/rsl_rl/train.py --task go2-mixed-moe-cts
       --physics newton_mjwarp --viz none --logger tensorboard)
"${train[@]}" --num_envs 64 --max_iterations 2 --seed 0 \
  --experiment_name "$EXP" --run_name smoke
find "$EXP" -name 'model_*.pt'
```

通过标准：两轮迭代完成、损失有限、进程正常退出且本次运行生成检查点。否则先排查日志，不要开始正式训练。64 个环境仅测流程。

## 3. 正式训练

沿用上节的 train 数组。默认配置为 8 专家、教师和学生环境比 3:1，每轮采样 24 步。先确认有单卡资源；显存不足可先降至 4096 环境，记录实际批量变化，不能视作同配置结果。需要线上评分时先做第 5 节。

```bash
seed=0
score_args=()  # 启用第 5 节时改为 score_args=(--robogauge --robogauge_port 9973)
"${train[@]}" --num_envs 16384 --max_iterations 100000 --seed "$seed" \
  --experiment_name rss_lab3_moe --run_name "scratch_s${seed}" "${score_args[@]}"
```

不传 resume 或 checkpoint。运行目录为 `logs/rsl_rl/rss_lab3_moe/<时间戳>_scratch_s0/`，默认每 500 轮保存。保留配置、日志、代码版本、工作区差异及模型。建议独立运行 seed 0、1、2；以相同迭代预算比较最终策略，另报最佳验证策略，不混用二者。

## 4. 恢复或回放

仅对可信、同任务的完整检查点操作。先列出并选定同一次实验的文件；恢复和回放二选一。续训的迭代数为追加量，按剩余预算调整。

```bash
find "$PWD/logs/rsl_rl/rss_lab3_moe" -name 'model_*.pt' | sort -V
read -r -p '完整检查点绝对路径: ' CKPT
```

```bash
"${train[@]}" --num_envs 16384 --seed 0 --resume --checkpoint "$CKPT" \
  --max_iterations 500 --experiment_name rss_lab3_moe --run_name resume_s0
```

```bash
python scripts/rsl_rl/play.py --task go2-mixed-moe-cts --physics newton_mjwarp \
  --viz none --num_envs 1 --checkpoint "$CKPT"
```

## 5. RoboGauge 评测

使用新版仓库，避免把 Lab 策略传给旧版 `docs/run_robogauge.py`。在同机独立终端完成第 1 节环境激活后执行，已有仓库时跳过克隆，已安装时跳过安装：

```bash
cd "$ROOT"
git clone https://github.com/wty-yy/RoboGauge.git RoboGauge-lab
cd RoboGauge-lab
git rev-parse HEAD
python -m pip install -e .
bash robogauge.sh --install
bash robogauge.sh --server --port 9973 --num-processes 4
```

确认服务监听后，在训练终端按第 3 节注释开启评分。检查运行目录下 `jit_models/policy_jit_<轮次>.pt` 与 `robogauge_results/results_<轮次>.yaml` 是否成对生成。记录评测版本、地形、摩擦、种子和轮次，按种子汇总 Score、Level 均值与标准差。

新版 README 报告 Score 0.6930、Level 8.40；匿名稿表 V 原版为 0.6745、7.81。两者是不同实现的参考值，不是本机成绩。迁移版仿真结果不能单独验证论文的真机预测结论。
