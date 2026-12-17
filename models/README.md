# Go2 MoE-CTS 学生策略 | 2026-12-17

[31K](31K/) · [75K](75K/) · [82.5K](82.5K/) · [100K](100K/) 均为自训检查点，100K 对应 model_99999.pt。顶层旧版 31K 文件保留。每个目录包含训练权重、exported/policy.onnx、params/deploy.yaml、SHA256SUMS、parity.json 和 mujoco.csv。进入对应目录运行 `sha256sum -c SHA256SUMS` 检查三个文件。

|模型|最大绝对误差|标准地形 PyTorch|标准地形 ONNX|
|---|---:|---:|---:|
|31K|5.54e-6|13/15|14/15|
|75K|9.30e-6|10/15|11/15|
|82.5K|1.22e-5|10/15|10/15|
|100K|6.78e-6|11/15|10/15|

CPU 单步对照使用已有 31K 评测采样的 503 个 MuJoCo、502 个 PhysX 输入，逐模型重新计算 PyTorch 与 ONNX 输出。未重跑 PhysX 闭环。MuJoCo 每种推理方式另有 35 次平地均未倾倒，标准地形为三类各 5 次，不含追加初态。单步相近不保证闭环一致。

## 接口与限制

[75K ONNX](75K/exported/policy.onnx) 输入 obs [1,450]，输出 actions [1,12]。按 [YAML](75K/params/deploy.yaml) 观测项顺序，每项从旧到新排列 10 帧。四份配置相同，按新版 MuJoCo 配置及本地 C++ 字段生成；电机映射沿用本地 Go2 模板，需现场核对。不要将仿真的指令范围直接作为首次实机限速。

本次 Python 闭环读取新版 MuJoCo 配置，不经过 C++ 或 deploy.yaml。Python 零填充，C++ [reset](../code/unitree_cpp_deploy/deploy/include/isaaclab/manager/manager_term_cfg.h) 重复初始观测。上机前先对齐并离线回放 C++ 预处理、动作映射与保护。参见[双平台部署手册](../docs/GO2_EDU_SIM2REAL.md)。

在 RSS2026 根目录重新生成（覆盖四个输出包，依赖本机训练日志、旧 31K 权重及采样文件）：

```bash
CUDA_VISIBLE_DEVICES='' ../go2-rl-lab-env/bin/python models/package_go2.py
```
