"""Separate wrapper-inclusive kernels and inference-lowering diagnostic."""
import sys,os,time,json,random
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch,numpy as np
from blokus.engine import State,Move,play
from blokus.g10_frozen import load
from blokus.nnue_cpu import SparseNet
from blokus.nnue_fast import NativeEvaluator
from blokus.nnue_policy_fast import CachedPolicy
from blokus.nnue_fused_policy import FusedPolicy
from blokus.nnue_fused import FusedSearch
R=Path('artifacts/nnue-fused');assert not (R/'boundary.json').exists();torch.set_num_threads(1);os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});plan=json.loads((R/'plan.json').read_text());rows=[]
def measure(fn):
 v=[]
 for j in range(36):
  t=time.perf_counter_ns();fn();dt=time.perf_counter_ns()-t
  if j>=5:v.append(dt/1000)
 return {'median_us':float(np.median(v)),'p95_us':float(np.percentile(v,95))}
p,_=load();fp=FusedPolicy(p);net=SparseNet();net.load_state_dict(torch.load(plan['models']['1751401']['path'],map_location='cpu',weights_only=False)['model']);ev=NativeEvaluator(net);f=FusedSearch(fp,500,8,6,value_evaluator=ev);fp.packer=f.packed_observation
for index,row in enumerate(json.loads(Path('artifacts/nnue-speed/development.json').read_text())):
 s=State()
 for m in row['prefix']:play(s,Move(*m) if m else None,validate=False)
 if s.done:continue
 _,qs=p._observation(s);move=qs[0].move if qs else None;acc=ev.full(s)
 rows.append({'index':index,'phase':row['phase'],'refresh_head':measure(lambda:f.kernel(s,move,acc,0)),'transition_delta_head':measure(lambda:f.kernel(s,move,acc,1))})
(R/'boundary.json').write_text(json.dumps({'rows':rows,'threads':1,'warmup':5,'repeats':31,'note':'Python call + argument conversion + native kernel, scalar return; internal timings separately in measurement.json'},indent=2));print({k:float(np.median([r[k]['median_us'] for r in rows])) for k in ['refresh_head','transition_delta_head']})
