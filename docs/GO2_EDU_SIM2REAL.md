# Go2 EDU Sim2Real | 从 Isaac Lab 训练到笔记本与 Jetson Orin NX 实机验证

## 遥控器按键速查

适用于当前双策略包。程序启动后先进入 Passive。按住组合中的第一个键，再点按第二个键。方向键指十字键，和摇杆分开使用。

| 按键组合 | 功能 | 生效条件 |
|---|---|---|
| L2 + A | 请求固定站立 FixStand | 从 Passive 进入，按预设关节角约 2 秒过渡到站姿 |
| 方向↑ + Start | 选择 31K | 上方向已绑定 |
| 方向↓ + Start | 选择 75K | 下方向已绑定 |
| 方向← + Start | 无策略 | 未配置 |
| 方向→ + Start | 无策略 | 未配置 |
| L2 + B | 请求阻尼 Passive | 各状态均监听，切换后可能失去支撑 |
| L2 + Y | 切换固定速度指令 | 当前配置已关闭，无效 |

**首次验证**须先完成台架与安全检查。分别从固定站立状态测试两个策略，等姿态稳定、摇杆回中后再选择策略。程序允许策略间直接切换，运动中切换尚未验证。

**阻尼与固定站立的区别**在于关节是否主动保持角度。Passive 用阻尼抵抗关节运动，不维持站姿，不能替代硬件急停。FixStand 通过关节位置控制保持预设站姿。在策略模式下，左摇杆控制前后和横移，右摇杆左右控制转向。摇杆回中仍由策略控制。

**当前部署入口**见 [real/README.md](../real/README.md)。目标端在解压目录运行 `bash real.sh check`，应显示上键 31K、下键 75K。以 [双策略配置](../real/deploy/robots/go2/config/config.yaml) 和 [按键代码](../real/deploy/robots/go2/main.cpp) 为准。旧包须先更新，程序启动时读取配置。

---

## 附录 · 旧版单策略流程

下文保留原版 `code/unitree_cpp_deploy` 的 75K 单模型示例。该示例把 75K 绑定到上键，路径、编译和启动命令均针对旧版。使用当前 `real/` 包时请跳过附录中的部署命令和按键说明。

适用：Go2 EDU，Isaac Lab 3.0 / Newton MJWarp 自训学生策略。[75K 模型包及离线结果](../models/README.md) 已生成，Python 仿真通过不代表实机已验证。两端编译、C++ 历史补帧对齐及硬件保护仍待验证。

## 全流程速览

第一次复现从训练开始；使用已有 75K 包时，先核对第 2 节的文件和评测记录，再从第 3 节搭建目标端。**当前只完成了 Python 侧验证。** 以下展示目标流程，不代表已跑通硬件。

```text
训练服务器
  Isaac Lab 3.0 + Newton MJWarp，4096 并行环境
  → MoE-CTS 教师与学生训练 → 保存多个检查点
  → 学生策略在 MuJoCo 固定场景、RoboGauge 压力场景中选模
  → 锁定检查点 → 导出 policy.onnx + deploy.yaml → 核对 SHA256
  → PyTorch / ONNX 同输入回放 → Python MuJoCo 闭环对比

目标端（先笔记本 B，再机载 NX A；每次只选一台）
  → 本机编译 go2_ctrl → C++ 与 Python 逐帧对齐
  → 与真机隔离的 SDK2 / DDS 双进程仿真 → 故障与时延测试
  → 停止仿真及全部命令发布器 → 接入实机网络，只读检查
  → 现场保护与控制权确认 → 受保护站立 → 零指令 → 低速平地
  → 安全停机、交还控制权 → 对比日志、决定复测或换端
```

### 同一控制器的两条闭环

ONNX Runtime 在 C++ 进程内推理；SDK2 通过 DDS 双向传递状态与命令，不负责推理。每个周期都要读回新的状态。下图的两个终点**互斥**，不能让仿真桥与真机同时接到同一控制链。

```text
仿真：MuJoCo 虚拟 Go2 + SDK2 桥
       ├─ LowState / 手柄 → DDS → C++ go2_ctrl → 观测与历史 → ONNX
       └─ 电机模型与物理步进 ← DDS / LowCmd ← 目标映射与保护 ← 12 维动作

实机：Go2 EDU 传感器与电机
       ├─ LowState / 手柄 → DDS → C++ go2_ctrl → 观测与历史 → ONNX
       └─ 电机执行与状态反馈 ← DDS / LowCmd ← 目标映射与保护 ← 12 维动作
```

两条链使用同版本控制器源码、同一策略包、状态机和指令约定。改变的是状态来源、命令接收方、网络和物理响应。原有 Python MuJoCo 测试直接调用策略与物理引擎，没有覆盖 C++、DDS、手柄状态机和硬件保护。

## Sim2Real 当前进度

截至 2026-12-17，四个自训检查点（31K、75K、82.5K、100K）的[模型包与离线验证结果](../models/README.md)均已归档。

| 阶段 | 状态 |
|---|---|
| 模型训练（至 100K） | 已完成 |
| ONNX 导出 | 已完成 |
| `deploy.yaml` 生成 | 已完成 |
| PyTorch 与 ONNX 单步推理一致性验证 | 已完成 |
| Python MuJoCo 闭环验证 | 已完成 |
| C++ 部署接口对齐 | 待完成 |
| C++ 控制器通过 SDK2 / DDS 与 MuJoCo 双进程联调 | 待完成 |
| Jetson Orin NX 与笔记本运行验证 | 待完成 |
| 实机通信及保护验证 | 待完成 |
| Go2 EDU 真机测试 | 待完成 |

**下一步：** 先对齐历史观测初始化。当前 Python 评测用零补齐历史，C++ 控制器则重复首帧。核对复位后的输入、动作和关节目标后，再按 [SONIC 参考流程第 4 节](GO2_REAL_SONIC.md)进行隔离双进程仿真。完成上述验证前不要接管真机。

## 1. 选择执行端

| 项目 | A：机载 Orin NX | B：网线笔记本上位机 |
|---|---|---|
| 控制链路 | NX 上的 go2_ctrl ↔ 内部以太网 ↔ Go2 | 笔记本上的 go2_ctrl ↔ 网线 ↔ Go2 EDU 开发网口 |
| 策略推理 | NX，Linux aarch64 | 笔记本，原生 Ubuntu x86_64 |
| 另一台设备 | 笔记本仅 SSH、取日志 | NX 不运行第二个底层控制器 |
| 首选用途 | 无外接控制线的场地试验 | 离线复现、观测排查、受保护的短距离测试 |
| 重点检查 | JetPack、动态库、温度、降频 | 网卡选择、调度延迟、丢包、线缆牵扯 |

建议先 B 后 A。两端使用**同一对模型与参数文件**，各自编译可执行文件。SSH 登录 NX 后在 NX 上运行仍是 A。B 不需要 NX 转发命令。两端都不需要安装 Isaac Lab。

> 先断开实机控制网络，完成第 2–5.2 节。只有第 5.2 节允许在隔离仿真中启动控制器。第 5.3 节仅接收实机状态；第 6 节全部签核前，禁止在实机网络启动 go2_ctrl，即使 Passive 也不是只读模式。

## 2. 训练服务器：准备唯一部署包

### 2.1 训练与选模

按 [Isaac Lab 训练手册](ISAACLAB3.md) 保存训练代码版本、种子、环境配置、奖励与地形课程、训练日志和检查点。部署只取学生编码器和 Actor，不给真机提供教师的特权观测。检查点编号从零开始，最终 100K 对应 model_99999.pt。

用相同指令、初态和地形比较不同检查点，先看跌倒与跟踪，再看多条件表现。不要只按最后一轮或训练回报选模型。

| 选模依据 | 自训 31K | 自训 75K | 自训 82.5K | 自训 100K |
|---|---:|---:|---:|---:|
| MuJoCo 固定地形达标（标准 + 追加，51 次） | 45 | 37 | 35 | 38 |
| RoboGauge 综合分（63 组条件） | 0.6458 | 0.6622 | 0.6507 | 0.6511 |

依据[选模报告](../figures/eval_100000/README.md)，先用 75K 验证综合策略，留 31K 作固定地形对照。RoboGauge 分数不是实机通过率。选择不同策略后，从打包校验重新开始，不在运行中切换未验收的权重。

### 2.2 校验与打包

在 RSS2026 根目录执行。若缺文件或哈希不匹配，先检查来源，不向目标机传输。

```bash
(cd models/75K && sha256sum -c SHA256SUMS)
```

需要从原检查点重新导出时，按[打包说明](../models/README.md)运行 [package_go2.py](../models/package_go2.py)。该脚本会重建四个模型包和测试结果，先归档旧版本。当前 YAML 由脚本按新版仿真参数和 C++ 字段构造，不是目标机自动标定结果。

已有包可跳过重新导出：从 RSS2026 根目录运行以下命令，将两个子目录放到第 3 节传输范围。部署前仍须完成下文离线验收。

```bash
DEST=code/unitree_cpp_deploy/logs/rsl_rl/go2_lab3_75000
mkdir -p "$DEST"
cp -r models/75K/exported models/75K/params "$DEST/"
```

从 RSS2026 根目录定位训练产物：

```bash
cd /path/to/MoE-CTS
RUN=go2_rl_lab/logs/rsl_rl/rss_lab3_moe/2026-12-15_16-04-14_resume_43k_gpu3
ls -lh "$RUN/model_75000.pt" "$RUN/params/env.yaml" "$RUN/params/agent.yaml"
sha256sum "$RUN/model_75000.pt"
```

[评测记录](../figures/eval_100000/README.md)：75K 的 RoboGauge 得分 0.6622，但固定高台阶仅 5/17。首测只考虑平地。历史评测用的 `go2_75k.pt` 是 TorchScript，训练检查点是另一种文件，两者均不能改名为 ONNX。

1. 在原训练环境按续训配置恢复 75000 检查点，使用 [MoE-CTS 导出器](../go2_rl_lab/source/rsl_rl/rsl_rl/moe_cts/exporter.py) 的 `export_policy_as_onnx` 导出学生编码器、Actor 和训练实际使用的归一化；不要导出教师或重复归一化。
2. 用同一环境和策略的 [部署配置导出逻辑](../go2_rl_lab/source/rsl_rl/rsl_rl/utils/export_model_config.py) 生成参数，逐字段对照 C++ 读取逻辑。缺失字段或不支持的观测项需适配，不要套用旧 137K 的 YAML。上述为代码入口，不是现成的 75K 一键导出命令。
3. 将产物按下面的**目标结构**置于部署仓库中。这里的目录名是新约定，不是已有权重。

```text
code/unitree_cpp_deploy/
├── deploy/robots/go2/config/config.yaml
└── logs/rsl_rl/go2_lab3_75000/
    ├── exported/policy.onnx
    └── params/deploy.yaml
```

### 2.3 Python 离线验收与接口约定

| 项目 | 期望与检查方法 |
|---|---|
| ONNX | 本地导出器指定 opset 18、IR 9、输入 obs、输出 actions。用实际文件核对，必须在两端各自的 ONNX Runtime 成功推理 |
| 历史 | 45 维单帧 × 10 帧，预期输入 [1,450]，输出 [1,12]。TorchScript 内存历史，ONNX 由外部提供历史。逐项核对按观测项分组、时间方向和复位补帧，不能默认直接串联十帧 |
| 关节 | 策略顺序 FL、FR、RL、RR，每腿 hip、thigh、calf。检查 SDK 电机编号和正方向，状态与动作映射互逆，避免重复重排 |
| 指令 | 机体系 vx、vy、yaw rate；区分手柄映射与网络缩放。核对重力投影、角速度、上一动作、零位和单位 |
| 仿真基准 | [新版配置](../go2_rl_lab/deploy/deploy_mujoco/config.yaml)：策略周期 20 ms，动作缩放 0.25，指令缩放 [0.5,1,1]，Kp/Kd 25/0.5。这不是已批准的真机增益；另核对站立过渡和底层发包周期 |

先检查 [75K 单步结果](../models/75K/parity.json)：503 个 MuJoCo 和 502 个 PhysX 历史输入的最大绝对误差约 9.30e-6，低于本次 FP32 排查线 1e-4。这里复用了历史输入，并未重跑 PhysX 闭环。

再看 [75K 闭环记录](../models/75K/mujoco.csv)：PyTorch 和 ONNX 平地均 35/35 未倾倒，标准地形分别达标 10/15 和 11/15。这里不含追加初态，不能直接与上表的 51 次比较。逐例核对差异，不以一次通过或平均分替代 C++ 验收。

## 3. 两端共同准备

在各自执行端准备部署仓库副本。例：从服务器向已有 SSH 别名的目标机传输，替换别名；无 SSH 时可离线拷贝。先确认模型包存在，勿覆盖已有部署目录。

```bash
# 服务器 RSS2026 根目录，选择一台目标机
TARGET=go2-nx
# 或 TARGET=go2-laptop
rsync -av --exclude='build/' --exclude='.git/' code/unitree_cpp_deploy/ "$TARGET:~/go2_lab3_deploy/"
```

以下在执行端运行。若已有厂商 SDK，先查版本及安装前缀，不覆盖预装环境。[Unitree SDK2 官方安装说明](https://github.com/unitreerobotics/unitree_sdk2#installation)；本项目默认从 /usr/local 查找部分 DDS 头文件。

```bash
uname -m
ip -br link
ip -br -4 addr
sudo apt update
sudo apt install build-essential cmake git libboost-all-dev libyaml-cpp-dev libeigen3-dev libfmt-dev libspdlog-dev
# 仅未安装 SDK2 时，在独立源码目录执行；记录实际提交
cd "$HOME"
git clone https://github.com/unitreerobotics/unitree_sdk2.git
git -C unitree_sdk2 rev-parse HEAD
cmake -S unitree_sdk2 -B unitree_sdk2/build
cmake --build unitree_sdk2/build -j2
sudo cmake --install unitree_sdk2/build
sudo ldconfig
```

在每台执行端设定变量，切换终端后需重新设置：

```bash
ROOT="$HOME/go2_lab3_deploy"
GO2="$ROOT/deploy/robots/go2"
PKG="$ROOT/logs/rsl_rl/go2_lab3_75000"
sha256sum "$PKG/exported/policy.onnx" "$PKG/params/deploy.yaml"
```

两台机的文件哈希须与服务器逐一一致。ONNX Runtime 解压到 `$ROOT/deploy/thirdparty/`，不能多嵌套一层。参考 [原部署 README](../code/unitree_cpp_deploy/README.md) 和 [ONNX Runtime 兼容表](https://onnxruntime.ai/docs/reference/compatibility.html)。下面版本是本地 CMake 写死的路径，不保证与现场系统兼容。

## 4. 选择 A 或 B，完成平台配置

### A. 机载 Jetson Orin NX

1. 用现场已配置的地址 SSH 登录 NX 或接本地终端。确认 `uname -m` 为 aarch64。以下变量和命令都在 NX 上执行，**不是在 SSH 客户端笔记本上执行**。
2. 用 `head -1 /etc/nv_tegra_release` 记录系统版本。按 [CMakeLists.txt](../code/unitree_cpp_deploy/deploy/robots/go2/CMakeLists.txt) 默认配置准备匹配 JetPack 的 ARM64 运行库。若换版本，同步修改头文件目录、链接库文件和下面的 ORT。包名含 gpu 不代表启用了 CUDA，须查实际执行提供程序和延迟。
3. 保留机载出厂网络配置。根据本机路由和设备交付资料确认通往运动控制板的接口，不要把管理 SSH 的 Wi-Fi 当作 DDS 网卡。

```bash
ORT="$ROOT/deploy/thirdparty/onnxruntime-linux-aarch64-gpu-1.16.0"
ip -4 route
read -rp '机载控制网口名: ' IFACE
ip -br addr show dev "$IFACE"
```

长时离线回放时用 `tegrastats` 观察温度和降频。SSH 断开不是停机机制，首测禁止开机自动启动。

### B. 笔记本通过网线直连

1. 将专用有线网口接 Go2 EDU 开发网口。用 `ip -br link` 对照插拔前后的链路状态识别网卡。控制期间禁止插拔。无需将笔记本设为网关。
2. 在笔记本副本的 `$GO2/CMakeLists.txt` 中注释 ARM64 的 include 和 lib 两行，取消 x64 的两行注释。确认使用 `onnxruntime-linux-x64-1.23.2/include` 与 `lib/libonnxruntime.so.1.23.2`。从 [ONNX Runtime 发布页](https://github.com/microsoft/onnxruntime/releases/tag/v1.23.2) 获取对应 x64 包。
3. 以交付资料为准核实控制网段、掩码和未占用地址，不要复用 NX 地址。若已有同网段地址，跳过新增连接。下面仅适用于使用 NetworkManager 的专用有线口，可能切换该口现有连接。

```bash
ORT="$ROOT/deploy/thirdparty/onnxruntime-linux-x64-1.23.2"
nmcli device status
read -rp '笔记本专用有线网口名: ' IFACE
read -rp '已确认空闲的笔记本 IPv4/前缀长度: ' HOST_CIDR
sudo nmcli con add type ethernet ifname "$IFACE" con-name go2-lab3 ipv4.method manual ipv4.addresses "$HOST_CIDR" ipv4.never-default yes connection.autoconnect no
sudo nmcli con up go2-lab3
ip -br addr show dev "$IFACE"
```

停机并解除控制后可用 `sudo nmcli con down go2-lab3` 停用专用连接。避免 Wi-Fi、VPN 与控制网段重叠。指定专人管理线缆，禁止拖线爬楼。

## 5. 从编译到实机只读检查

### 5.1 编译与选择策略

在选定执行端，沿用第 3、4 节变量。保持目录名为 build，[param.h](../code/unitree_cpp_deploy/deploy/include/param.h) 据此定位项目根目录。

```bash
ls "$ORT/include/onnxruntime_cxx_api.h" "$ORT"/lib/libonnxruntime.so*
export LD_LIBRARY_PATH="$ORT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cmake -S "$GO2" -B "$GO2/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$GO2/build" -j2
file "$GO2/build/go2_ctrl"
ldd "$GO2/build/go2_ctrl"
```

若有 not found、架构不符或链接旧库，停止。不要跨架构复制 build。检查 [config.yaml](../code/unitree_cpp_deploy/deploy/robots/go2/config/config.yaml)，备份后只修改 FSM.Velocity 下对应字段，保留其他字段和层级：

```yaml
    policy_dir_up: ../../../logs/rsl_rl/go2_lab3_75000
    policy_dir_down: null
    policy_dir_left: null
    policy_dir_right: null
    fixed_command:
      enabled: false
      lin_vel_x: 0.0
      lin_vel_y: 0.0
      ang_vel_z: 0.0
      duration: 3.0
```

原配置上键是 137K、下键是高速策略，固定指令选项默认启用。关闭该选项不等于手柄限速，仍需独立限制指令、变化率和动作范围。路径相对于 deploy/robots/go2。核查 [加载代码](../code/unitree_cpp_deploy/deploy/robots/go2/src/State_RLBase.cpp) 指向唯一指定目录。

### 5.2 隔离仿真：先比输入，再跑完整控制器

**待接入。** 当前仓库的 Python 评测不能代替以下步骤。先在与实机物理隔离的环境中准备离线回放工具和仿真桥。缺任一项就停在这里，不改用真机排错。

1. **逐帧回放。** 用不创建命令发布器的 C++ 测试入口，向 Python 和 C++ 输入完全相同的原始 IMU、关节、指令和上一动作序列。覆盖复位、前 10 帧、缓冲滚动、方向反转和状态切换。检查 [C++ 历史缓存](../code/unitree_cpp_deploy/deploy/include/isaaclab/manager/manager_term_cfg.h) 与 [Python 实现](../figures/physx_31k/policy.py) 的补帧差异，明确并统一规则后再测。
2. **定位首个偏差。** 依次记录 450 维输入、12 维网络输出、缩放后的关节目标和电机编号。输入不同先查顺序、单位和重复归一化；输入一致但动作不同再查模型哈希和推理后端；动作一致但目标不同则查零位、映射和限幅。
3. **双进程联调。** 使用下表两端。DDS 只允许回环通信，核对域、消息类型、时间戳、CRC、手柄和关节顺序。仅传入 lo 不足以证明隔离。本地控制器初始化使用域 0，不要假定仿真桥默认域与其相同。

| 进程 | 职责 | 留存证据 |
|---|---|---|
| 终端 1：MuJoCo + SDK2 桥 | 发布模拟状态，接收 LowCmd，执行电机模型和物理步进 | 仿真步长、消息频率、命令到关节响应、无实机流量的检查记录 |
| 终端 2：目标端 go2_ctrl | 使用与实机相同的策略包和状态机，接收模拟状态并发送目标 | 策略路径与哈希、状态转换、目标轨迹、每周期时间 |

可评估 [宇树官方 unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco) 作为桥接候选；本项目尚未验证其与当前 Go2 资产和控制器的兼容性。不要将未验证的启动命令当作已打通的入口。

**通过条件：** 隔离环境可重复完成复位、站立、零指令保持、低速启动、转向和受控停止。记录状态年龄、推理和完整周期的 P99、最大值及超期次数。先在仿真注入旧帧、断流、手柄失联、异常数值与超限，核对每种故障的预期保护和实际响应。若保护失效、时延超出预先约定的预算或动作差异无法解释，保留日志并退回对应环节，不进入真机网络。

### 5.3 停止仿真，实机只读

关闭仿真桥、控制器及自动重启服务，确认无残余命令发布器。接入唯一目标端，按第 4 节重新确认真实接口，不能沿用回环接口。**只读阶段不启动控制器。**

```bash
read -rp '经确认的运动控制板 IPv4: ' CTRL_IP
ip route get "$CTRL_IP"
ip -s link show dev "$IFACE"
ping -I "$IFACE" -c 4 "$CTRL_IP"
```

路由的 dev 必须与 IFACE 一致。ICMP 不代表 DDS 正常。用已审阅的 SDK2 纯订阅程序读取 rt/lowstate，确认没有创建 LowCmd 发布器；检查时间戳、丢帧、关节、IMU、手柄轴向与中位。没有纯订阅工具时先补齐，不能用电机控制示例代替。无数据先查网卡、域 0、组播和防火墙规则，不要全局关闭防火墙。

## 6. 实机放行与切换

每次换模型、换执行端、换固件均重新检查。任何一项未完成都不进入带动力测试。

- [ ] 第 2 节和第 5 节均有验收记录，目标端计时达标，实机 CRC 校验开启。策略周期 20 ms 不代表底层总线周期。
- [ ] 操作员与保护员共同核对目标端、网卡、模型与配置哈希、指令范围、停止条件和紧急处置。确认模拟桥已停止。
- [ ] 在仿真或受控台架验证状态过期、手柄失联、进程崩溃、网络中断、非有限值、关节越界时的保护及独立停机路径。不能假定进程退出会自动卸力。
- [ ] 核对本机固件对应的 [宇树开发文档](https://support.unitree.com/) 和交付说明，确认低层控制权切换流程。现场有受训操作员、独立急停、防跌落支撑和净空，无人员位于腿部运动范围内。
- [ ] 确认厂商运动服务与自定义控制器不会同时发命令。检查 NX、笔记本和自启动服务；[main.cpp](../code/unitree_cpp_deploy/deploy/robots/go2/main.cpp) 的频道冲突分支中显式 exit 已被注释，不能依赖它保证互斥。

**仅放行后**，在唯一执行端的同一 Bash 终端使用下列 75K 入口。该命令会进入实际控制流程，绝非网络测试。输入确认只防误触，不替代上述检查：

```bash
if read -rp "接管 Go2：$HOSTNAME / ${IFACE:?未指定控制网口} / 75K，输入 REAL-75K 确认：" ACK && [[ "$ACK" == REAL-75K ]]; then
  "$GO2/build/go2_ctrl" --network "$IFACE"
fi
```

1. 核对启动日志中的策略路径、网卡及状态更新。出现 lowcmd 冲突、异常姿态或抖动立即按现场停机预案处理。
2. 本地状态机：初始 Passive；L2 + A 请求 FixStand；Start + 方向上请求所选策略；L2 + B 请求 Passive。**Passive 是阻尼状态，不是硬件急停，可能失去支撑。** 不使用固定指令快捷键。
3. 先在防跌落保护下检查静止和零指令，确认方向、姿态、温度与时延正常后再做限速平地短测。记录实际速度、指令、倾角、延迟和异常，不把仿真得分记为实机成功率。
4. 结束或切换：指令回零，按现场规程支撑并安全停机，确认旧端停止发布且不会自动重启，再恢复厂商控制或切换另一端。不得以拔网线、断 SSH 或直接杀进程代替停机。

## 7. 试验记录与回归

每次试验单独建档，保存时间、代码版本、策略与配置哈希、平台、原始状态、手柄指令、网络动作、关节目标、时延、停止原因和视频。标明是 Python 仿真、DDS 仿真、台架还是真机。记录总尝试数、达标数、跌倒和人工中止，不只保留成功视频。

| 现象 | 下一步 |
|---|---|
| 首帧或切换状态时动作突变 | 回到 5.2，查补帧、上一动作和站立过渡 |
| Python 正常而 DDS 仿真异常 | 对比关节顺序、消息时钟、PD、命令保持和电机模型 |
| DDS 仿真正常而真机异常 | 停机并保存日志，离线复核实测延迟、姿态坐标系、饱和与接触差异，不在带动力状态试调 |
| 笔记本通过，改用 NX | 沿用同一策略包，从第 3 节重新编译验收，重复第 5–6 节，不继承笔记本的放行结果 |
| 修改权重、观测、增益或保护逻辑 | 记录变更，重新核对模型包，重跑受影响的仿真及目标端验收；保留上次通过版本供离线回归 |

| 日期 / 执行端 | 固件、SDK2、ORT | 模型及参数 SHA256 | 网卡 | 周期 P99 / 最大值 | 保护验证 | 平地结果 |
|---|---|---|---|---|---|---|
| NX | 待填 | 待填 | 待填 | 未测 | 未验证 | 未测 |
| 笔记本 | 待填 | 待填 | 待填 | 未测 | 未验证 | 未测 |

新版项目指向 [作者 go2 分支](https://github.com/wty-yy/unitree_cpp_deploy/tree/go2)。本文命令以 RSS2026 内置 C++ 快照为准；切换上游版本前重新核对模型接口、按键、路径和安全逻辑。
