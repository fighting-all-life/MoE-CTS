import csv, sys
from pathlib import Path
import torch
import numpy as np
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent))
import evaluate as e
first=e.RUN
second=first.parent/'2026-12-15_16-04-14_resume_43k_gpu3'
header='step case offset upright passed seconds vx vy wz rmse_x rmse_y rmse_wz x y z tilt_max'.split()
traces={}
with torch.inference_mode(), (out/'trials.csv').open('w') as f,(out/'extra.csv').open('w') as g:
    main,extra=csv.writer(f),csv.writer(g)
    main.writerow(header)
    extra.writerow(header)
    for step in [100000,82500,31000,75000,'ref']:
        e.RUN=second if step in (75000,82500,100000) else first
        p=e.load(99999 if step==100000 else step)
        for case in e.commands:
            for k in [0,-1,1,-2,2]:
                row,z=e.trial(p,case,k*.06)
                main.writerow([step,case,k*.06,*row])
                traces[f'{step}_{case}_{k}']=z
            if case in e.terrains:
                for k in range(-11,12,2):
                    row,z=e.trial(p,case,k/100)
                    extra.writerow([step,case,k/100,*row])
        f.flush()
        g.flush()
        print(step,'complete',flush=True)
np.savez_compressed(out/'traces.npz',**traces)
