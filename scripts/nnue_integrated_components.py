"""Same-state exposed API diagnostics, distinct from fused internal hot path."""
import sys,os,time,json,random
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch,numpy as np
from blokus.engine import State,Move,play
from blokus.g10_frozen import load
from blokus.nnue_cpu import SparseNet
from blokus.nnue_fast import NativeEvaluator
from blokus.nnue_fused import FusedSearch
from blokus.nnue_integrated import IntegratedSearch
from blokus.nnue_conv_adapter import ConvPolicy
R=Path('artifacts/nnue-integrated');assert not (R/'components.json').exists();torch.set_num_threads(1);os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});start=time.perf_counter();plan=json.load(open(R/'plan.json'));p,_=load(1751401);net=SparseNet();net.load_state_dict(torch.load(plan['models']['1751401']['path'],weights_only=False,map_location='cpu')['model']);ev=NativeEvaluator(net);pol=[ConvPolicy(p,1) for _ in range(2)];agents=[FusedSearch(pol[0],60000,8,2,value_evaluator=ev),IntegratedSearch(pol[1],60000,8,2,value_evaluator=ev,integration_mode=4)];rows=[]
for a,q in zip(agents,pol):q.packer=a.packed_observation
for idx,row in enumerate(json.load(open(R/'development.json'))[::8]):
 s=State()
 for m in row['prefix']:play(s,Move(*m) if m else None,validate=False)
 if s.done:continue
 obs,qs=agents[0].packed_observation(s);m=qs[0].move if qs else None;acc=ev.full(s)
 fns=[lambda:agents[0].packed_observation(s),lambda:agents[1].packed_observation(s),lambda:pol[0].kernel.forward(*obs,3),lambda:agents[0].kernel(s,m,acc,0),lambda:agents[1].kernel(s,m,acc,0),lambda:agents[0].kernel(s,m,acc,1),lambda:agents[1].kernel(s,m,acc,1)];ts=[[] for _ in fns]
 for j in range(36):
  for k in (range(len(fns)) if j%2 else reversed(range(len(fns)))):
   t=time.perf_counter();fns[k]();dt=time.perf_counter()-t
   if j>=5:ts[k].append(dt*1e6)
 rows.append({'index':idx*8,'phase':row['phase'],'legal':len(qs),'micro':{k:{'median_us':float(np.median(v)),'p95_us':float(np.percentile(v,95))} for k,v in zip(['previous_pack','selected_pack_public','unchanged_policy_kernel','previous_refresh','selected_refresh','previous_delta','selected_delta'],ts)}})
(R/'components.json').write_text(json.dumps({'rows':rows,'seconds':time.perf_counter()-start,'warmup':5,'repeats':31,'affinity':list(os.sched_getaffinity(0)),'threads':1,'note':'Public pack includes State conversion and candidate object list; selected interior search bypasses both. Kernel is previous unchanged convolution wrapper on prepared input. These independent timings are not additive full policy costs. Both delta APIs include native state transition.'},indent=2));print({k:float(np.median([r['micro'][k]['median_us'] for r in rows])) for k in rows[0]['micro']})
