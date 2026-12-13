# RoboGauge 与 Go2 MoE-CTS 复现手册

**当前主线：[Isaac Lab 3.0 迁移复现与训练](ISAACLAB3.md)**。本机使用 `go2_rl_lab`，请直接按链接中的步骤执行。下文的 137k 权重、环境和训练命令仅用于原版对照，不是新版训练的前置步骤。

## 原版 Isaac Gym 路线

目标论文为 匿名稿《Toward Reliable Sim-to-Real Predictability for MoE-based Robust Quadrupedal Locomotion》（Paper ID 1098，16 页）。按该稿表 III–VI、XI–XIII 对照数值。视频和三部分代码见[项目主页](https://robogauge.github.io/)与[论文代码](https://github.com/robogauge/code)。

**建议先执行第 1、2 节**，在 CPU 上用随附的 137k 策略建立评测基线，再决定是否投入 GPU 重训。第 3 节复现原训练，第 4 节安排消融和统计，第 5 节验证真机预测能力。只有实机数据才能回答论文 Q1。

| 阶段 | 交付物 | 本机验证状态 |
|---|---|---|
| 公开策略回放 | 平地六指标、双地形压力测试 | 已跑通，见第 1 节 |
| 完整 Sim2Sim | 7 个方向地形 × 9 组摩擦、总分与等级 | 命令已给出，待运行 |
| 从零训练 | MoE、CTS 各 3 个独立训练种子及消融 | 当前用户工作区未找到 Isaac Gym 的 gym_38.so，需准备旧版 SDK |
| 预测与实机 | 同一策略的三方误差表、逐试次记录 | 本地未见原始动捕和电机时序，需要另取数据或实测 |

## 1. 在当前服务器跑通公开策略

在同一个 Bash 终端按顺序执行。当前的 Python 3.12.16、Torch 2.11.0+cu128 环境提供 Torch 和 ONNX Runtime。用 uv 临时叠加评测依赖，避免将旧版 RoboGauge 的 NumPy 1.20 写进该环境。服务器 570.86.10 驱动下，这条 CPU 路径无需启动 Isaac Sim 或图形窗口。

```bash
set -eo pipefail
export ROOT="$PWD"
cd "$ROOT"
export PY="$(command -v python)"
export UV="$(command -v uv)"
export MODEL="$ROOT/code/unitree_cpp_deploy/logs/rsl_rl/go2_moe_cts_expert_goal_137000_0.6745/exported/policy.onnx"
export RG_LOGS="$ROOT/runs/robogauge"
mkdir -p "$RG_LOGS" "$ROOT/runs/meta"
test -s "$MODEL"
sha256sum "$MODEL" docs/run_robogauge.py | tee "$ROOT/runs/meta/inputs.sha256"
git -C code rev-parse HEAD
git -C code status --short > "$ROOT/runs/meta/code-status.txt"
git -C code diff --binary HEAD > "$ROOT/runs/meta/code.patch"
rgpy() {
  "$UV" run --no-project --python "$PY" --with dm-control==1.0.53 --with mujoco==4.1.0 \
    --index-url https://mirrors.nju.edu.cn/pypi/web/simple python "$@"
}
gauge() {
  rgpy "$ROOT/docs/run_robogauge.py" --headless --model-path "$MODEL" "$@"
}
rgpy -c 'import importlib.metadata as m; print(sorted((d.name,d.version) for d in m.distributions()))' > "$ROOT/runs/meta/eval-env.txt"
gauge --task-name go2_moe.flat --experiment-name smoke --seed 0 --friction 1 --base-mass 0
```

检查日志最后的 `Saved metric results` 和 `results.yaml`。本机单次实测 `summary.terrain_quality_score.mean@50 = 0.6901`，均值 0.7866。无 DISPLAY 时 GLFW 会警告，若有完整 YAML 且无异常即可继续。以下小规模测试覆盖 spawn 子进程、非平地搜索、三种子汇总，约 88 秒为本机一次观测。

```bash
stress() {
  local label=$1
  shift
  gauge --task-name go2_moe --experiment-name "$label" --stress-benchmark \
    --num-processes "${WORKERS:-2}" --base-masses 0 \
    --seeds 0 1 2 --search-seeds 0 1 2 3 4 "$@"
}
stress pilot --stress-terrain-names flat wave --frictions 1.0
```

本机测得 flat 0.6971、wave 0.2875（L*=3），两者均值 0.4923。该值只用于检查流程。评测使用 MuJoCo 4.1.0、dm-control 1.0.53、ONNX Runtime 1.26.0 的 CPU provider。原训练仓库固定 MuJoCo 3.2.3，原评测仓库仅规定下限。若更换仿真器版本，单独记录一列，并用相同权重重跑 pilot 量化漂移。

**权重与输入。** 本地 `code` HEAD 为 `f116b00a934262348f41cbfd0d07cc4cb6fbf8d8`，存在未提交差异，以上命令保存工作树差异。匿名稿 SHA-256 为 `a697ace08119aad8f4aae933055d5d7ff348e02f858a12cb89f2a9c2b63c8252`，137k 模型为 `bc08253fd68f661bf6be5ce5ca70cec555c3fde2c397d23fbe9814a998e056f5`。另一个 54k 模型用于平地高速实验。模型目录名里的 0.6745 仅作来源线索。

原评测器调用 `torch.jit.load`，本地缺默认的 137k TorchScript。配套 [run_robogauge.py](run_robogauge.py) 在进程内适配 ONNX，复用原任务、传感器、PD 和评分。每帧依次是角速度、投影重力、指令、关节位置差、关节速度、上次动作，维度 3/3/3/12/12/12。每次 reset 清零，按时间从旧到新维护 5 帧，按观测项分别展开后拼成 [1,225]，读取动作 [1,12]、门控 [1,8]、隐向量 [1,32]。控制周期 0.02 s，仿真步长 0.002 s。取得同一模型的 JIT 后，再用同一批轨迹对齐 reset、动作和隐向量，建议最大绝对差小于 1e-4；目前只验证了 ONNX 路径。见[导出器](../code/go2_rl_gym/legged_gym/utils/exporter.py)和[观测组装](../code/RoboGauge/robogauge/tasks/robots/go2/go2.py)。

## 2. 完整评测与验收

每个策略用唯一标签。保留子任务日志，先从 2 个进程起步，按可用 CPU 和内存调整 WORKERS。正式实验显式传 obstacle，默认列表会漏掉它。单独的方向任务用 slope_fd 等注册名。下列九个摩擦值采用[仓库压力测试示例](../code/RoboGauge/CMD.md)，对应论文的 M=9。质量增量为 0 kg，其余延迟和噪声沿用评测配置。额外负载扫描应单列。

```bash
full() {
  stress "$1" --stress-terrain-names flat wave slope_fd slope_bd stairs_fd stairs_bd obstacle \
    --frictions 0.5 0.75 1.0 1.25 1.5 1.75 2.0 2.25 2.5
}
export LABEL="published137k_$(date +%Y%m%d_%H%M%S)"
WORKERS=4 full "$LABEL"
```

用下面的检查器核实覆盖率，避免子进程报错后汇总器仍输出不完整结果。可先令 `LABEL=pilot` 验证两格。每个标签保留一次结果，同名多次运行时显式选择对应目录。

```bash
rgpy - "$RG_LOGS/go2_moe_stress_$LABEL" "$LABEL" <<'PY'
import math, re, sys, yaml
from pathlib import Path
files = list(Path(sys.argv[1]).glob("*/stress_benchmark_results.yaml"))
assert len(files) == 1, files
data = yaml.safe_load(files[0].read_text())
pilot = sys.argv[2] == "pilot"
terrains = "flat wave".split() if pilot else "flat wave slope_fd slope_bd stairs_fd stairs_bd obstacle".split()
frictions = [1.] if pilot else [i / 4 for i in range(2, 11)]
expected = {(t, f) for t in terrains for f in frictions}
cells, levels = {}, []
for k, row in data.items():
    match = re.fullmatch(r"(.+)_(None|\d+)_baseMass([\d.]+)_friction([\d.]+)", k)
    if not match:
        continue
    t, level, mass, f = match.groups()
    key = (t, float(f))
    assert key in expected and key not in cells and float(mass) == 0, k
    if t != "flat":
        assert 0 <= int(level) <= 10
        levels.append(int(level))
    if row is None:
        assert level == "0", k
        cells[key] = 0.
        continue
    assert len(row["success"]) == 3, k
    score = float(row["summary"]["terrain_quality_score"]["mean@50"].split()[0])
    assert 0 <= score <= 1, k
    cells[key] = score
assert set(cells) == expected, expected - set(cells)
score = sum(cells.values()) / len(cells)
assert math.isclose(score, data["benchmark_score"], abs_tol=1e-4)
print(files[0], len(cells), score, "nonflat level", sum(levels)/len(levels), data["scores"])
PY
```

逐项审计 [Level](../code/RoboGauge/robogauge/tasks/pipeline/level_pipeline.py)、[单目标评分](../code/RoboGauge/robogauge/tasks/gauge/goals/base_goal.py) 和 [Stress](../code/RoboGauge/robogauge/tasks/pipeline/stress_pipeline.py)：

1. 六个非平地方向用 target_pos_velocity 二分搜索 1–10 级。图 3 和代码按五个种子至少四个成功通过，正文写“超过 80%”，附录另有三种子描述。主结果用代码的 ≥80%，争议实验另跑 5/5。未通过第一级记 0，程序异常需重跑。平地跳过搜索。
2. 在选中等级用三个种子跑最大速度和急停（6）及对角速度（8）。线速度、角速度跟踪各权重 2，关节功率、限位、姿态、力矩平滑各 1。对归一化高分优指标计算 Q=(线²×角²×功率×限位×姿态×平滑)^(1/8)。代码逐条指令算 Q，按目标升序取最差 50%（至少一个），再汇总目标与种子。表 XII、XIII 同时保存 mean、mean@25、mean@50。代码的 @25 也取低端，论文文字有歧义。
3. 非平地 S=0.09×(L*−1)+0.19×Q，平地直接取 Q。每地形平均 9 格，再平均 7 项。归档 benchmark_score、scores、summary 与所有失败格。表 V 的 Level 暂按 54 个非平地格含零平均，保留原始等级以便复核。表 V 的 Tracking、Safety、Quality 可按六项 mean@50 两两平均（跟踪两项、功率与限位、姿态与平滑）。
4. 首先核对表 XIII 中 Ours 的 mean@50，按上文顺序为 0.6885、0.5961、0.5536、0.5562、0.7578、0.7472、0.8219。七项均值 0.674471，四舍五入得到表 V 的 0.6745。建议预先规定总分绝对偏差 ≤0.02 且单地形偏差 ≤0.05 为近似复现；这是本方案的工程容差。超差先查版本、模型哈希、历史顺序、地形方向、指令裁剪和漏格，再讨论训练。

## 3. 原版 Isaac Gym 训练与导出

[原作者训练说明](../code/go2_rl_gym/doc/setup.md) 使用 Python 3.8、PyTorch 2.3.1 cu121、Isaac Gym。另一个本地仓库 [go2_rl_lab](../go2_rl_lab/README.zh-CN.md) 已改用 Newton MJWarp，适合另做迁移实验。先按下面的原训练栈复现。SDK 需从 NVIDIA 获取 Isaac Gym Preview 4 Linux 版，将解压后的 isaacgym 目录放在 `$ROOT/vendor/isaacgym` 或设置 GYM。以下为待实机执行的训练步骤。

```bash
export GYM="${GYM:-$ROOT/vendor/isaacgym}"
test -f "$GYM/python/isaacgym/_bindings/linux-x86_64/gym_38.so"
export TRAIN="$ROOT/code/go2_rl_gym"
export V="$ROOT/.venv-gym38"
"$UV" venv "$V" --python 3.8 --seed
export TP="$V/bin/python"
"$UV" pip install --python "$TP" torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 \
  --index-url https://download.pytorch.org/whl/cu121
"$UV" pip install --python "$TP" 'setuptools<70' wheel ninja numpy==1.20.0 \
  scipy==1.10.1 matplotlib==3.6.3 tensorboard==2.14.0 google-auth==2.45.0 \
  mujoco==3.2.3 pyyaml onnx==1.17.0 pygame
"$UV" pip install --python "$TP" --no-build-isolation -e "$GYM/python" \
  -e "$TRAIN/rsl_rl" -e "$TRAIN"
export LD_LIBRARY_PATH="$("$TP" -c 'import sys; print(sys.base_prefix + "/lib")'):${LD_LIBRARY_PATH:-}"
"$TP" -c 'import isaacgym; from isaacgym import gymtorch; import torch; print(torch.__version__); assert torch.cuda.is_available()'
"$UV" pip freeze --python "$TP" > "$ROOT/runs/meta/train-env.txt"
nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv
```

若 uv 无法取得旧 Python，可用 `conda create -y -p "$V" python=3.8 pip` 替换建环境命令。若 SDK 自带依赖与仓库冲突，记录解析报告并在独立环境复核。优先检查 Python 动态库、C++ 编译器、Ninja、GPU 可见性及 Isaac Gym 在 Torch 之前导入。出现 `gym_38.so` 缺失时先解决 SDK，仍可继续第 1、2 节。

**保证种子生效。** [task_registry.py](../code/go2_rl_gym/legged_gym/utils/task_registry.py) 在创建环境时先读 train_cfg.seed，而 [helpers.py](../code/go2_rl_gym/legged_gym/utils/helpers.py) 在创建 runner 时才应用命令行训练种子。下面从注册表提前赋值，避免三次都按默认 0 初始化。按调度分配设置 GPU，示例每次只使用一个可见设备。

```bash
export GPU="${GPU:?请先设置分配到的 GPU 编号，例如 export GPU=2}"
train_one() (
  cd "$TRAIN"
  local task=$1 seed=$2 envs=$3 iters=$4 exp=$5
  CUDA_VISIBLE_DEVICES="$GPU" PYTHONHASHSEED="$seed" "$TP" - \
    --task "$task" --seed "$seed" --num_envs "$envs" --max_iterations "$iters" \
    --experiment_name "$exp" --run_name "s$seed" --headless \
    --sim_device cuda:0 --rl_device cuda:0 <<'PY'
from legged_gym.scripts.train import get_args, task_registry, train
args = get_args()
task_registry.train_cfgs[args.task].seed = args.seed
train(args)
PY
)
train_one go2_moe_cts 1 256 10 smoke_moe
find "$TRAIN/logs/smoke_moe" -name model_10.pt
```

先确认出现 `Setting seed: 1`、loss 有限且最终有 model_10.pt。再按 8192 环境跑 500 轮测速，去掉首次编译时间，用稳定区间每轮秒数 × 150000 / 3600 估算单次 GPU 小时。按 checkpoint 文件大小 × 301 × 运行数预留空间。显存不足时缩小规模仅用于调试，正式比较保留 8192。

```bash
for TASK in go2_moe_cts go2_cts; do
  for SEED in 0 1 2; do
    train_one "$TASK" "$SEED" 8192 150000 "rss_${TASK}_s$SEED"
  done
done
```

训练按 [Go2 配置](../code/go2_rl_gym/legged_gym/envs/go2/go2_config.py) 与 [CTS 基类](../code/go2_rl_gym/legged_gym/envs/base/legged_robot_config.py) 执行。每轮 24 步，单次约 295 亿环境步，每 500 轮保存。训练种子 0/1/2 是本方案选择。检查教师环境比例 0.75、特权输入 263、学生 45×5、8 专家、32 维 latent、负载均衡系数 0.01。按式 2–3 记录门控均值、latent 损失和专家使用率。核对 PD 20/0.5、动作缩放 0.25、decimation 4。中间 checkpoint 的 iter 字段来自 runner.current_learning_iteration，续训前对照文件名和保存时机检查偏移，另行验证课程状态。max_iterations 表示本次追加轮数。

**导出并回评。** 先用 smoke_moe 的 10 轮做接口测试。正式运行改 EXP 和 CKPT，明确指定 RUN 目录。保持同一实验串行导出，避免共用 exported 目录覆盖。play 会在导出后继续回放。

```bash
TASK=go2_moe_cts
EXP=smoke_moe
CKPT=10
mapfile -t MATCHES < <(find "$TRAIN/logs/$EXP" -mindepth 2 -maxdepth 2 -name "model_$CKPT.pt" -printf '%h\n')
test "${#MATCHES[@]}" -eq 1
RUN=$(basename "${MATCHES[0]}")
CUDA_VISIBLE_DEVICES="$GPU" "$TP" "$TRAIN/legged_gym/scripts/play.py" \
  --task "$TASK" --experiment_name "$EXP" --load_run "$RUN" --checkpoint "$CKPT" --headless
DEST="$ROOT/runs/policies/$EXP/$RUN/$CKPT"
mkdir -p "$DEST"
cp "$TRAIN/logs/$EXP/exported/policies/policy.pt" "$DEST/"
export MODEL="$DEST/policy.pt"
sha256sum "$MODEL"
gauge --task-name go2_moe.flat --experiment-name "${EXP}_${CKPT}" --seed 0
```

[导出器](../code/go2_rl_gym/legged_gym/utils/exporter.py) 的 CTS 也返回 (action, (None, latent))，可使用 go2_moe 读取双返回值。仅返回动作的模型用 go2。先检查 reset 和返回形状；原始 model_N.pt 是训练字典。对合格的正式权重执行 `LABEL="${EXP}_${RUN}_${CKPT}"` 和 `full "$LABEL"`。异步 runner 默认提交 go2，须先验证模型接口和评测协议一致，再用其结果选模。

## 4. 实验矩阵与判定

| 对照 | 训练任务 | 原稿 Score / Level |
|---|---|---|
| MoE-CTS | go2_moe_cts | 0.6745 / 7.81 |
| CTS | go2_cts | 0.58 / 6.81 |
| MoE-NG | go2_moe_ng_cts | 0.6637 / 7.67 |
| AC-MoE | go2_ac_moe_cts | 0.6589 / 7.56 |
| MCP | go2_mcp_cts | 0.6513 / 7.52 |
| HIM、DreamWaQ | 本地注册表缺这两项，需取对应实现或原模型 | 0.53 / 5.94、0.47 / 5.15 |

- 表 IV–V、图 4–5。将消融任务逐个替换进训练循环。主对照 6 次，三项消融另 9 次。每次按相同预算选候选，建议每 10k 轮及 137k 轮全评，150k 收尾，按完整 benchmark_score 选最佳。该频率为本方案折中，原稿未给完整选模清单。复核每种方法三种子的最好值、均值、标准差及配对差，保留发散记录。表 V 参考跟踪 0.6574、安全 0.7765、质量 0.7722。分数相差很小，按各种子实际排序报告，单个峰值不足以证明改进。HIM 与 DreamWaQ 训练及评测纵向上限 1 m/s，CTS 和 MoE 平地 2 m/s；非平地评测另有 1 m/s 裁剪，逐项存档。
- 表 I、VIII–X、图 13。训练摩擦 0.5–1.5，载荷 ±1 kg，连杆质量和 PD 乘数 0.9–1.1，质心各轴 ±3 cm，恢复系数 0–0.5，电机强度 0.8–1.2、零偏 ±0.035 rad，延迟 0–20 ms。指令绝对上限 (vx,vy,yaw) 在 0、20k、50k 轮分别为 (0.5,0.5,1)、(1,1,1.5)、(2,1,2)，再按地形截断。按附录 B 复核静止、极值及原地转向采样。用独立配置对照固定范围且关动态重采样和动态 σ、仅开启 dynamic_resample_commands、完整课程加 dynamic_sigma。固定范围需预先登记，建议 ±1 m/s。按 (第二组峰值/第一组峰值−1)×100% 复核约 11% 的声称，另画 flat 和训练地形曲线。
- 图 6、17。对 MoE 与 CTS 各取相同方向和地形的 5 s 片段，每段约 250 帧。启用 Go2MoEConfig.control.save_additional_output，按 reset 分段读取 moe_info_*.npz，剔除空轨迹。前进、后退、左转、右转及平地、波浪、楼梯、障碍等量抽样，每个模型联合拟合一次二维 PCA，记录解释方差，按地形上色。保留 8 个专家平均使用率。图中方向分离仅作描述。
- 每条记录至少保存模型哈希、代码版本与差异、环境清单、训练 seed、迭代号、评测 seed、地形、等级、摩擦、负载、成功标记、六维得分和 YAML 路径。全量结果另存按模型汇总的 CSV；程序异常、零级失败、未取得基线三者分别标记。

## 5. Sim2Real 预测与实机验证

1. 表 III、XI 需要同一套策略在 Isaac Gym、MuJoCo、Go2 上的同步记录。原文选取训练表现好但迁移差的模型，需向作者确认其哈希和轨迹。若使用 137k 公开模型重新采集，标注为独立验证。按 [部署说明](../code/unitree_cpp_deploy/README.md) 匹配模型与参数，在具备操作人员、保护吊架和急停条件的场地先完成低速平地验证。
2. 五个机身标记、90 Hz 动捕与电机时间戳对齐到同一坐标系，按统一窗口计算六项。分别测平地前进 1 m/s、横移 0.5 m/s、偏航 1 rad/s，以及 10 cm 楼梯前进 1 m/s。各条件先逐项取 |模拟−实测|，前进与楼梯等权合并后与横移、偏航三组等权平均，再按跟踪、安全、质量各两项平均。表 XI 有舍入，保留原始精度。表 III 的三项平均绝对误差目标为 MuJoCo 0.0558/0.0117/0.0120，Isaac Gym 0.0883/0.0333/0.0380。若有多策略数据，再报告跨策略的秩相关和区间。
3. 表 VI 单独统计突发侧拉、15.5 cm 瓷砖楼梯、30 cm 障碍的成功分母，原稿 Ours 为 18/20、85/85、17/20。楼梯计步，保留尝试次数和用时。高速平地另取 54k 专用策略，对照图 9 的 8 m 跑道、2.16 s 达 4.01 m/s。实机未执行的项目统一写“待验证”，避免用视频或模拟数据填充。

最终报告分别列出公开策略复评、从零训练、消融、实机预测四类证据。若只能使用现有 Isaac Lab 环境，沿用第 1–2 节评测公开模型，依据 [Lab 迁移说明](../go2_rl_lab/docs/from_gym_to_lab.zh-CN.md) 另建实验组，先对齐输入历史、关节排列、PD、时钟及动作缩放，再比较模拟器差异。
