"""New seq82 bridge profile; saved old benchmarks are never rerun."""
import sys,os,json,time,random,platform
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,torch
from blokus.engine import State,Move,play
from blokus.g10_frozen import load
from blokus.nnue_cpu import SparseNet
from blokus.nnue_fast import NativeEvaluator
from blokus.nnue_fused import FusedSearch
from blokus.nnue_conv_adapter import ConvPolicy
R=Path('artifacts/nnue-integrated');assert not (R/'profile.json').exists()
torch.set_num_threads(1);os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});plan=json.load(open(R/'plan.json'));rows=[];start=time.perf_counter()
def bench(fn):
 v=[]
 for i in range(36):
  t=time.perf_counter();fn();dt=time.perf_counter()-t
  if i>=5:v.append(dt*1e6)
 return {'median_us':float(np.median(v)),'p95_us':float(np.percentile(v,95))}
p,_=load(1751401);q=ConvPolicy(p,1);net=SparseNet();net.load_state_dict(torch.load(plan['models']['1751401']['path'],weights_only=False,map_location='cpu')['model']);a=FusedSearch(q,60000,8,2,value_evaluator=NativeEvaluator(net));q.packer=a.packed_observation
for idx,row in enumerate(json.load(open('artifacts/nnue-conv-depth/development.json'))[::8]):
 s=State()
 for m in row['prefix']:play(s,Move(*m) if m else None,validate=False)
 if s.done:continue
 obs,qs=a.packed_observation(s);l,v,_=q.kernel.forward(*obs,3);lt=torch.from_numpy(l);key=(tuple(s.boards),tuple(s.remaining),tuple(s.last),s.turn,s.passes);cache={key:(l,v,qs)}
 def uncached():q.cache=None;return q.infer(s)
 micro={'pack':bench(lambda:a.packed_observation(s)),'kernel':bench(lambda:q.kernel.forward(*obs,3)),'rank':bench(lambda:lt.argsort(descending=True).cpu().tolist()),'infer_uncached':bench(uncached),'infer_cached':bench(lambda:q.infer(s)),'cache_key_lookup':bench(lambda:cache.get((tuple(s.boards),tuple(s.remaining),tuple(s.last),s.turn,s.passes))),'full_search':bench(lambda:a.act(s,random.Random(82)))}
 rows.append({'index':idx*8,'phase':row['phase'],'legal':len(qs),'micro':micro,'kernel_components':q.kernel.forward(*obs,3,True)[2]})
(R/'profile.json').write_text(json.dumps({'rows':rows,'seconds':time.perf_counter()-start,'affinity':list(os.sched_getaffinity(0)),'threads':1,'load':os.getloadavg(),'machine':platform.platform(),'warmup':5,'repeats':31},indent=2));print({k:float(np.median([r['micro'][k]['median_us'] for r in rows])) for k in rows[0]['micro']})
