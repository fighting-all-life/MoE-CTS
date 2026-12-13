"""Run the local RoboGauge CLI with the released MoE ONNX or an exported JIT."""
import os
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
GAUGE = ROOT / "code/RoboGauge"
sys.path.insert(0, str(GAUGE))
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
os.environ.setdefault("MUJOCO_GL", "glfw")

import numpy as np
import torch
import robogauge

robogauge.ROBOGAUGE_LOGS_DIR = str(Path(os.getenv("RG_LOGS", ROOT / "runs/robogauge")).resolve())
from robogauge.tasks.robots import base_robot


class MoEPolicy(torch.nn.Module):
    def __init__(self, path):
        super().__init__()
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.reset()

    def reset(self):
        self.history = np.zeros((5, 45), dtype=np.float32)

    def forward(self, obs):
        self.history[:-1] = self.history[1:]
        self.history[-1] = obs.detach().cpu().numpy().reshape(45)
        # The deployment graph groups the five frames by observation term.
        terms = np.split(self.history, [3, 6, 9, 21, 33], axis=1)
        inputs = np.concatenate([term.reshape(1, -1) for term in terms], axis=1)
        outputs = self.session.run(["actions", "weights", "latent"], {"obs": inputs})
        for value, width in zip(outputs, (12, 8, 32)):
            if value.shape != (1, width) or not np.isfinite(value).all():
                raise ValueError(f"Invalid policy output, expected finite [1, {width}]")
        action, weights, latent = map(torch.from_numpy, outputs)
        return action, (weights, latent)


def load_policy(path):
    if Path(path).suffix == ".onnx":
        return MoEPolicy(path)
    return torch.jit.load(path, map_location="cpu")


# Only BaseRobot's model loader needs adaptation. Spawned workers run this too.
base_robot.torch = SimpleNamespace(jit=SimpleNamespace(load=load_policy))

if __name__ == "__main__":
    runpy.run_path(str(GAUGE / "robogauge/scripts/run.py"), run_name="__main__")
