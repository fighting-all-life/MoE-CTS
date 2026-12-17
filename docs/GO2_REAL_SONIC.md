# Go2 EDU 实机操作手册：参考 NVIDIA SONIC 的 Sim → Real 流程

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

适用：MoE-CTS 学生策略，笔记本有线直连或机载 Jetson Orin NX。首次以 75K 为例。本文按 NVlabs/GR00T-WholeBodyControl 的 G1 SONIC 编写，非 G1 操作说明。环境安装和两种硬件的编译细节见[原手册第 3–5 节](GO2_EDU_SIM2REAL.md)。

**进度与完整流程以 [Go2 EDU 主手册](GO2_EDU_SIM2REAL.md) 为准。** [75K 部署包及 Python 离线结果](../models/README.md) 已归档。C++ 历史补帧对齐、双进程仿真桥接、现场保护和实机试验仍待验证。本文是验收顺序，不是已验证的启动记录。

## 1. SONIC 是如何上实机的？

[官方快速入门](https://github.com/NVlabs/GR00T-WholeBodyControl/blob/main/docs/source/getting_started/quickstart.md)把模拟器与控制器分成两个进程。仿真先启动 MuJoCo，再在 gear_sonic_deploy 里运行 `bash deploy.sh sim`。真机不启动 MuJoCo，由 `./deploy.sh real` 连接 G1。两条命令仅属于 SONIC，不能拿来启动 Go2。

[启动脚本](https://github.com/NVlabs/GR00T-WholeBodyControl/blob/main/gear_sonic_deploy/deploy.sh)做了四件事：

1. 选择通信端点。sim 用回环口；real 优先寻找 192.168.123.x 所在接口，还可能回退至其他非回环口。它也支持显式接口。这个网段不是本机地址证明。
2. 检查编码器、解码器、规划器、观测配置和运动数据，构建 C++ 程序，打印运行参数。
3. 向操作者展示目标，要求确认后启动同一个 g1_deploy_onnx_ref。仿真分支添加禁用 CRC 检查的选项；不要把它带入实机。
4. 控制程序启动和策略接管分开。G1 快速入门的键盘操作只适用于该控制器，不是 Go2 手柄操作，也不能替代独立急停。

迁移重点：让**实际要上机的控制程序**先与虚拟机器人通信。无需把 G1 的规划器、动作库或 TensorRT 引入 Go2 速度控制。Go2 沿用 SDK2、ONNX Runtime 和本地状态机。

## 2. 先决定谁拥有控制权

| 选择 | 在哪里执行 go2_ctrl | 指定的网口 | 另一端 |
|---|---|---|---|
| B：先在笔记本调试 | Ubuntu x86_64 笔记本 | 直连 EDU 开发口的有线网卡 | NX 不发布低层命令 |
| A：再转机载 | Orin NX aarch64 本机，可 SSH 登录 | 通往运动控制板的内部接口 | 笔记本仅监视和收日志 |

在目标端按原手册编译到 deploy/robots/go2/build。两端分别构建，不复制二进制和动态库。禁止自动回退网卡、默认选 real、开机自启动和两个控制端并发。每次切换平台从第 3 节重新验收。

## 3. Prepare：锁定一份可核验的策略包

服务器 RSS2026 下的 [打包脚本](../models/package_go2.py) 定义了 31K、75K、82.5K、100K 的输出布局。脚本存在不等于包已生成。旧的 models/go2_31000.onnx 和评测用 go2_75k.pt 都不是完整的 75K 包。

| 产物 | 用途 |
|---|---|
| models/75K/exported/policy.onnx | 学生推理，预期输入 [1,450]，输出 [1,12] |
| models/75K/params/deploy.yaml | 定义传感器和指令如何拼成输入，以及输出怎样变成关节目标，包括映射、历史、缩放、零位和 PD |
| deploy/robots/go2/config/config.yaml | 选择状态机策略目录、手柄入口与固定指令开关，不是模型参数 |

在服务器上运行只读检查。文件缺失、为空或哈希不符就停止：

```bash
(
  set -eu
  cd /path/to/MoE-CTS/models/75K
  test -s exported/policy.onnx
  test -s params/deploy.yaml
  sha256sum exported/policy.onnx params/deploy.yaml
)
```

把验收后的 exported 和 params 两个目录作为一对放进目标端的 ~/go2_lab3_deploy/logs/rsl_rl/go2_lab3_75000/。按[原手册第 5 节](GO2_EDU_SIM2REAL.md)只保留 policy_dir_up 指向该目录，其他方向置 null，fixed_command.enabled 设为 false。默认配置指向旧模型，不得直接启用。启动日志须核对最终解析出的目录。

## 4. Sim：两个层次都要通过

**第一层：离线数值与闭环测试。** 用同样的原始 IMU、关节、指令和上一动作，比较 Python 与 C++ 每一步的 450 维输入、12 个动作和映射后目标。覆盖复位、首帧填充、10 帧缓冲滚动、指令反转以及状态切换。先排查按观测项分组的历史顺序和重复缩放，再比较 ONNX 输出。用该 ONNX 重跑 MuJoCo，不用旧 TorchScript 成绩代替。

**第二层：SONIC 式双进程测试，目前待接入。** 在与真机物理隔离的机器上完成，DDS 只允许本机回环，不能靠给程序传 lo 来证明完全隔离。

| 终端 | 职责 | 通过标准 |
|---|---|---|
| 1：Go2 MuJoCo + SDK2 桥 | 发布模拟 LowState 和手柄状态，接收 LowCmd，应用电机模型 | 校验消息类型、时钟、CRC 和关节顺序，确认无实机网络流量 |
| 2：目标版 go2_ctrl | 使用与实机相同的 ONNX、YAML 和手柄状态机，网络指向回环 | 能复位、站立、零指令保持、低速启动和受控停止，实际动作与第一层一致 |

现有 [Python MuJoCo 入口](../go2_rl_lab/deploy/deploy_mujoco/deploy_go2.py) 不等于上述 DDS 桥。可评估 [Unitree 官方模拟器](https://github.com/unitreerobotics/unitree_mujoco) 作为桥接候选，先核对协议与本地控制器的兼容性。缺桥接时到此停止，不能将网络目标改成实机来排错。

在隔离仿真和受保护台架上验证失联、旧帧、手柄丢失、进程崩溃、NaN 和超限处理。记录状态年龄、推理及全周期 P99/最大值、超期次数。策略周期 20 ms 不等于电机发包周期。必须验证控制端失效后仍有效的独立保护。

## 5. Check：只读检查，不发布 LowCmd

选择第 2 节的唯一执行端。下列检查不启动控制器。输入现场确认的控制板地址和网卡，不填 SSH 管理地址。

```bash
ROOT="$HOME/go2_lab3_deploy"
GO2="$ROOT/deploy/robots/go2"
PKG="$ROOT/logs/rsl_rl/go2_lab3_75000"
read -rp '控制网口: ' IFACE
read -rp '运动控制板 IPv4: ' CTRL_IP
ip -br addr show dev "${IFACE:?}"
ip route get "${CTRL_IP:?}"
ip -s link show dev "$IFACE"
sha256sum "$PKG/exported/policy.onnx" "$PKG/params/deploy.yaml"
ldd "$GO2/build/go2_ctrl"
```

人工确认：路由 dev 等于 IFACE，动态库无缺失，哈希与服务器一致。使用经过审阅且不创建命令发布器的 SDK2 订阅工具，检查 rt/lowstate 的时间戳、丢帧、姿态、关节方向和手柄中位。ping 成功不能证明 DDS 正常。没有只读工具就先补齐，go2_ctrl 的 Passive 也会发命令。

## 6. Real：人工确认后才可以接管

- [ ] 两层仿真、目标端时延和保护测试都有记录；实机校验保持开启。
- [ ] 现场人员已按[宇树对应固件说明](https://support.unitree.com/)确认控制权交接和恢复流程，已布置防跌落支撑、净空和独立急停。有线测试另有人管理线缆。
- [ ] 已验证指令限幅、变化率限制、关节目标和失联保护。关闭固定指令不等于已限速。
- [ ] 已停止模拟桥和其他发布器，包括另一台设备与自动重启服务。不能仅依赖 [main.cpp](../code/unitree_cpp_deploy/deploy/robots/go2/main.cpp) 的冲突提示，其显式退出语句被注释。
- [ ] 操作员与保护员共同复述执行端、网卡、策略哈希、试验范围和停止预案。不确定即取消。

**以下是真实控制入口，不是自检命令。** 仅在全部签核后，在刚完成检查的同一终端使用。此确认只防误触，不检查上述条件。

```bash
if read -rp "接管 Go2：$HOSTNAME / ${IFACE:?未指定控制网口} / 75K，输入 REAL-75K 确认：" ACK && [[ "$ACK" == REAL-75K ]]; then
  "$GO2/build/go2_ctrl" --network "$IFACE"
fi
```

核对连接状态、加载目录及姿态。发现频道冲突、抖动或异常目标，立即执行现场停止预案。按本地 [Go2 状态机](../code/unitree_cpp_deploy/deploy/robots/go2/main.cpp)：Passive 起始，L2 + A 请求 FixStand；站稳、手柄中位且保护员确认后，Start + 方向上请求 75K。先检查零指令，随后只做受保护的平地低速短测。不要用 G1 键盘指令或尝试固定前进。

**结束与换机：** 指令回零，按现场规程支撑并停机。L2 + B 只请求阻尼 Passive，可能失去支撑，不是硬件急停。不得用断 SSH、拔线或杀进程代替停机。确认旧端不再发布且不会重启，再恢复厂商服务或换端重验。

## 7. 现场记录

| 执行端 | 软件版本和模型双哈希 | C++ 仿真 | 只读状态 | 超时与独立停机 | 平地结果 | 操作员 / 保护员 |
|---|---|---|---|---|---|---|
| 笔记本 | 待填 | 未验 | 未验 | 未验 | 未测 | 待签 |
| NX | 待填 | 未验 | 未验 | 未验 | 未测 | 待签 |

本手册没有创建 Go2 的 deploy.sh，也不把 G1 的 real 开关当作 Go2 已有功能。复现时保留源码提交号、固件、SDK2、运行库版本及原始日志。
