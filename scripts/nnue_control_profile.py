"""Isolated instrumented profile; selected integrated sources are untouched."""
import os,sys,json,time,random,resource
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch,numpy as np
from blokus.engine import State,Move,play
from blokus.g10_frozen import load
from blokus.nnue_cpu import SparseNet
from blokus.nnue_fast import NativeEvaluator
from blokus.nnue_conv_adapter import ConvPolicy
from blokus.nnue_control_profile import ControlProfileSearch
from blokus.nnue_integrated import IntegratedSearch
R=Path('artifacts/nnue-native-control');assert not (R/'profile.json').exists();torch.set_num_threads(1);os.sched_setaffinity(0,{max(os.sched_getaffinity(0))});plan=json.load(open(R/'plan.json'));start=time.perf_counter();rows=[]
p,_=load(1751401);net=SparseNet();net.load_state_dict(torch.load(plan['models']['1751401']['path'],map_location='cpu',weights_only=False)['model']);ev=NativeEvaluator(net)
a=[]
for cls in [IntegratedSearch,ControlProfileSearch]:
 q=ConvPolicy(p,1);x=cls(q,60000,8,4,value_evaluator=ev,integration_mode=4);q.packer=x.packed_observation;a.append(x)
for idx,row in enumerate(json.load(open('artifacts/nnue-integrated/development.json'))):
 if idx%16:continue
 s=State()
 for m in row['prefix']:play(s,Move(*m) if m else None,validate=False)
 if s.done:continue
 timings=[[],[]]
 for j in range(10):
  for k in (range(2) if j%2 else reversed(range(2))):
   t=time.perf_counter();a[k].act(s,random.Random(95));dt=time.perf_counter()-t
   if j>=3:timings[k].append(dt)
 assert all(a[0].stats.get(k)==a[1].stats.get(k) for k in ['nodes','visits','cache_hits','cutoffs','root_moves','selected_move','root_scores'])
 rows.append(dict(index=idx,phase=row['phase'],baseline=a[0].stats,profile=a[1].stats,timing=[dict(median=float(np.median(v)),p95=float(np.percentile(v,95))) for v in timings]))
 print(idx,flush=True)
(R/'profile.json').write_text(json.dumps(dict(rows=rows,seconds=time.perf_counter()-start,affinity=list(os.sched_getaffinity(0)),maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,note='Instrumented timing includes clock overhead; separately timed uninstrumented baseline; CPU distinct from 8 campaign workers; no speed selection.'),indent=2))
