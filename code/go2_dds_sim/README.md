# Go2 EDU：SDK2 双进程仿真

仅用于本机 Linux x86_64。固定 lo、DDS domain 87、每次随机话题前缀。不能连接真机。Python 只负责配置和进程管理，两个 C++ 子进程使用 Unitree SDK2 的 LowState_ 和 LowCmd_ 收发，ONNX 和 MuJoCo 均为原生库。

## 首次准备

在 RSS2026 根目录执行。服务器已准备依赖时跳过下载。依赖放在同级 go2-sim-deps 目录，不写系统路径。

```bash
mkdir -p ../go2-sim-deps
git -c http.version=HTTP/1.1 clone --depth 1 https://github.com/unitreerobotics/unitree_sdk2.git ../go2-sim-deps/git-sdk
curl -fsSL https://raw.githubusercontent.com/microsoft/onnxruntime/v1.18.1/include/onnxruntime/core/session/onnxruntime_c_api.h -o ../go2-sim-deps/onnxruntime_c_api.h
```

使用现有 go2-rl-lab-env 中的 MuJoCo 3.12.0 和 ONNX Runtime 1.26.0（使用 ORT 第 18 版 C API），以及项目自带的 nlohmann/json。需要 g++ 和 C++17。

## 运行

本次 SDK2 提交 b7fec6020eb93d4c059a6edf19905e12a75a8d3d。75K 实测见 [summary.json](results/75K/summary.json)。平地、普通阶梯、陡坡、高台阶分别前进 11.06、11.07、9.54、5.59 m，高台阶倾倒。四场各 600 帧，Python ORT 同输入回放最大差值为 0。故障注入在第 11 帧停止。

```bash
cd /path/to/MoE-CTS
PY=../go2-rl-lab-env/bin/python
SIM=code/go2_dds_sim
$PY $SIM/run.py --build --model 75K --terrain flat
$PY $SIM/run.py --terrain stairs
$PY $SIM/run.py --terrain cross_slope
$PY $SIM/run.py --terrain cross_stairs
$PY $SIM/run.py --fault
$PY $SIM/verify.py
```

首次 --build 编译后自动跑平地。后续可省略。切换模型时每条命令（包括 verify）都要指定相同的 --model；支持 31K、75K、82.5K、100K。相同模型和场景重跑覆盖结果。不要并发写同一路径。

## 协议与验收范围

1. 模拟端加载新版部署场景，按 SDK 顺序 FR、FL、RR、RL 采集状态。初始化采用默认目标，先执行 4 个 5 ms 子步，再发布首帧。
2. 控制端按 deploy.yaml 映射为 FL、FR、RL、RR，填入机身角速度、重力投影、前进 1 m/s 指令、相对关节角、关节速度、上次动作。分项滚动 10 帧，初始补零。ONNX 输入 450、输出 12。发送目标角、Kp、Kd。
3. 模拟端只接受帧号匹配的响应，按 PD 和训练电机力矩速度包络推进。首帧允许 DDS 发现，后续等待最多 500 ms。--fault 在第 11 帧退出控制端，模拟端应超时停止，仅留下 10 个完整响应。
4. results/75K 下 trace.csv 保存位姿和往返时间，policy.bin 是每帧 450+12 个 float32。verify.py 检查序号、仿真时钟、历史更新、上次动作及 Python ORT 逐帧回放，输出 summary.json。往返耗时剔除首帧发现，包含推理和日志开销。

每个场景仅一个初态，600 个策略周期共 12 秒。仿真按帧等待，不强制墙钟 50 Hz。对照标准为前进至少 9 m 且全程倾角不超过 65 度；跌倒后仍记录到结束，不能只看终点。回放误差检验相同输入的推理，不独立证明所有传感器预处理正确。

这是独立的仿真控制器，不是原有 go2_ctrl 状态机。使用模拟帧编号（tick / reserve）和私有话题，不含真机 CRC、手柄、站立切换和独立硬件保护；不得直接改成真机网卡。
