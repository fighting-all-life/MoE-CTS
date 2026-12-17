# Go2 31K | RoboGauge Stress Benchmark

2026-12-14。**benchmark_score = 0.6457650794**，非平地等级均值 7.7593（54 项，含 0）。检查 7 × 9 = 63 个唯一组合，按每个任务 terrain_quality_score 的 mean@50 值、等级 0 计零，先平均摩擦档再平均地形，复算与原始总分一致。该分数不是通过率。等级均值为另算指标。

[热力图](RoboGauge_31k.png) · [PDF](RoboGauge_31k.pdf) · [63 项明细](results.csv) · [原始评分](stress_benchmark_results.yaml) · [日志](stdout.log) · [子任务](subtasks.tar.xz)

| 任务 | 得分 | 平均等级 |
|---|---:|---:|
| flat | 0.6309 | 不搜索 |
| wave | 0.6425 | 7.67 |
| slope_fd | 0.5588 | 6.56 |
| slope_bd | 0.5633 | 6.67 |
| stairs_fd | 0.7982 | 9.67 |
| stairs_bd | 0.5173 | 6.33 |
| obstacle | 0.8094 | 9.67 |

障碍和正向阶梯得分高，反向阶梯最低。摩擦 0.2 时七项平均 0.3102，0.8 时 0.8013。低摩擦是后续重点，尤其 slope_fd 在 0.2 时未通过首级。不能由此直接推断真机表现。

[31K 权重](../../models/model_31000.pt) 的 actor 和 student_moe_encoder 全部 24 个参数张量写入同架构的 TorchScript 学生部署模板，逐张量核对，清空历史后保存为 [go2_31k.pt](go2_31k.pt)。使用 wty-yy/RoboGauge 1.1.9，提交 add2c7ee0185ea8fd93d242f86e1c8cac6e9913b。独立环境 Python 3.10、MuJoCo 3.2.3、dm-control 1.0.23、PyTorch 2.4.1 CPU。按服务端默认组合，32 个 CPU 工作进程。未更新训练参数。

从 RSS2026 目录复现（新结果在 RoboGauge-lab/logs 下，汇总脚本读取当前目录中已归档的 YAML）：

```bash
env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/RoboGauge-lab" MPLBACKEND=Agg RoboGauge-lab/.venv/bin/python -u RoboGauge-lab/robogauge/scripts/run.py --task-name go2_lab_1.3.1 --experiment-name go2_31k --model-path "$PWD/figures/RoboGauge/go2_31k.pt" --stress-benchmark --stress-terrain-names flat wave slope_fd slope_bd stairs_fd stairs_bd obstacle --num-processes 32 --seeds 0 1 2 --search-seeds 0 1 2 3 4 --frictions 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0 --compress-logs --headless
RoboGauge-lab/.venv/bin/python figures/RoboGauge/summarize.py
```
