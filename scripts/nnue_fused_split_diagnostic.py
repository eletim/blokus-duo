import sys,os,json,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch,numpy as np
from blokus.engine import State,Move,play
from blokus.g10_frozen import load
from blokus.ppo_policy import collate
from blokus.nnue_policy_fast import CachedPolicy
from blokus.nnue_policy_split import SplitPolicy
R=Path('artifacts/nnue-fused');assert not (R/'split-policy.json').exists();torch.set_num_threads(1);os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});rows=[]
with torch.inference_mode():
 for seed in [1751401,1751402,1751403]:
  p,_=load(seed);cp=CachedPolicy(p);args=collate([p._observation(State())[0]],'cpu');sp=SplitPolicy(p.model,args)
  try:sp(*args,deadline=0)
  except TimeoutError:pass
  else:raise AssertionError('deadline boundary not checked')
  for i,row in enumerate(json.loads(Path('artifacts/nnue-speed/development.json').read_text())):
   s=State()
   for m in row['prefix']:play(s,Move(*m) if m else None,validate=False)
   if s.done:continue
   args=collate([p._observation(s)[0]],'cpu');a=cp.model(*args);b=sp(*args);equal=all(torch.equal(x,y) for x,y in zip(a,b));v=[[],[]]
   for j in range(36):
    for k in ([0,1] if j%2 else [1,0]):
     t=time.perf_counter_ns();[cp.model,sp][k](*args);dt=(time.perf_counter_ns()-t)/1000
     if j>=5:v[k].append(dt)
   rows.append({'seed':seed,'index':i,'equal':equal,'original_median_us':float(np.median(v[0])),'split_median_us':float(np.median(v[1])),'original_p95_us':float(np.percentile(v[0],95)),'split_p95_us':float(np.percentile(v[1],95))})
(R/'split-policy.json').write_text(json.dumps({'rows':rows,'deadline_boundary_test':True,'selected':False,'reason':'Development diagnostic only; compare before selection. Does not preempt a kernel or OS scheduling.'},indent=2));print('equal',all(x['equal'] for x in rows),'original/split sum',sum(x['original_median_us'] for x in rows),sum(x['split_median_us'] for x in rows))
