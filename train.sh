#!/usr/bin/env bash
set -eo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${GO2_ENV:-}" ]]; then
  source "$GO2_ENV/bin/activate"
elif [[ -f "$root/../go2-rl-lab-env/bin/activate" ]]; then
  source "$root/../go2-rl-lab-env/bin/activate"
fi
cd "$root/go2_rl_lab"
export PYTHONPATH="$PWD/source/go2_rl_lab:$PWD/source/rsl_rl${PYTHONPATH:+:$PYTHONPATH}"
nvrtc="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/nvidia/cuda_nvrtc/lib"
export LD_LIBRARY_PATH="$nvrtc${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec python -u scripts/rsl_rl/train.py --task go2-mixed-moe-cts \
  --physics newton_mjwarp --viz none --num_envs 4096 --max_iterations 100000 \
  --seed 0 --logger tensorboard --experiment_name rss_lab3_moe --run_name scratch_4096_s0 "$@"
