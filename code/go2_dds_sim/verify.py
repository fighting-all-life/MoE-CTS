"""Check paired frames, history shifts and ONNX actions from the native processes."""
from pathlib import Path
import argparse
import json
import numpy as np
import onnxruntime as ort

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--model', default='75K')
parser.add_argument('--steps', type=int, default=600)
args = parser.parse_args()
options = ort.SessionOptions()
options.intra_op_num_threads = 1
session = ort.InferenceSession(str(here.parents[1]/'models'/args.model/'exported/policy.onnx'),
                               options, providers=['CPUExecutionProvider'])
root = here/'results'/args.model
report = {}
for terrain in ('flat','stairs','cross_slope','cross_stairs','flat_fault'):
    folder = root/terrain
    trace = np.genfromtxt(folder/'trace.csv', names=True, delimiter=',')
    data = np.fromfile(folder/'policy.bin', dtype=np.float32).reshape(-1,462)
    n = 10 if terrain=='flat_fault' else args.steps
    np.testing.assert_array_equal(trace['tick'],np.arange(1,n+1))
    np.testing.assert_allclose(trace['time'],np.arange(1,n+1)*.02)
    if len(data)!=n or not np.isfinite(data).all() or not np.isfinite(trace.tolist()).all():
        raise ValueError(terrain)
    for term in np.split(data[:,:450],[30,60,90,210,330],axis=1):
        h=term.reshape(n,10,-1)
        np.testing.assert_array_equal(h[0,:9],0)
        np.testing.assert_array_equal(h[1:,:9],h[:-1,1:])
    np.testing.assert_array_equal(data[1:,438:450], data[:-1,450:].clip(-100,100))
    actions=np.vstack([session.run(None,{'obs':row[None,:450]})[0] for row in data])
    diff=float(np.abs(actions-data[:,450:]).max())
    if diff>1e-4:
        raise ValueError(diff)
    rtt=trace['rtt_ms'][1:]
    report[terrain]=dict(frames=n,x_m=float(trace['x'][-1]),max_tilt=float(trace['tilt_deg'].max()),
                         p99_ms=float(np.percentile(rtt,99)),max_ms=float(rtt.max()),max_abs=diff)
print(json.dumps(report,indent=2))
(root/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
