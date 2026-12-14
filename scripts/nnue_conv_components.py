"""Matched profiled convolution timings; separate from unprofiled selection timings."""
import sys,os,json,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,torch
from blokus.engine import State,Move,play
from blokus.g10_frozen import load
from blokus.nnue_policy_native import NativePolicyKernel
from blokus.nnue_policy_conv import ConvPolicyKernel
R=Path('artifacts/nnue-conv-depth');assert not (R/'components.json').exists();torch.set_num_threads(1);os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});out=[]
for seed in [1751401,1751402,1751403]:
 p,_=load(seed);ks=[NativePolicyKernel(p.model),ConvPolicyKernel(p.model,0),ConvPolicyKernel(p.model,1)]
 for i,row in enumerate(json.load(open(R/'development.json'))):
  if i%16:continue
  s=State()
  for m in row['prefix']:play(s,Move(*m) if m else None,validate=False)
  if s.done:continue
  obs,_=p._observation(s);samples=[[] for _ in ks]
  for j in range(36):
   for k in (range(3) if j%2 else reversed(range(3))):
    _,_,prof=ks[k].forward(*obs,3,True)
    if j>=5:samples[k].append(prof)
  out.append({'seed':seed,'index':i,'profile':[{key:{'median_us':float(np.median([x[key] for x in v]))*1e6,'p95_us':float(np.percentile([x[key] for x in v],95))*1e6} for key in v[0]} for v in samples]})
(R/'components.json').write_text(json.dumps({'rows':out,'warmup':5,'repeats':31,'variants':['previous-native','output-simd','spatial-simd'],'affinity':list(os.sched_getaffinity(0)),'note':'Internal instrumented calls; do not mix with unprofiled whole-search ratios.'},indent=2));print([{k:float(np.median([x['profile'][i][k]['median_us'] for x in out])) for k in ['conv','native_total']} for i in range(3)])
