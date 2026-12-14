"""New policy stage: preset gates; interleaved profile and fixed-work comparisons."""
import sys,os,json,time,random
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch,numpy as np
from blokus.engine import State,Move,play
from blokus.g10_frozen import load
from blokus.ppo_policy import collate
from blokus.nnue_cpu import SparseNet
from blokus.nnue_fast import NativeEvaluator
from blokus.nnue_fused import FusedSearch
from blokus.nnue_fused_policy import FusedPolicy
from blokus.nnue_policy_adapter import NativePolicy
R=Path('artifacts/nnue-policy');assert not (R/'measurement.json').exists();torch.set_num_threads(1);os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});start=time.perf_counter();plan=json.loads((R/'plan.json').read_text());rows=[]
def stats(v):return {'median_us':float(np.median(v))*1e6,'p95_us':float(np.percentile(v,95))*1e6}
for seed in [1751401,1751402,1751403]:
 p,_=load(seed);ps=[FusedPolicy(p)]+[NativePolicy(p,i) for i in range(4)];n=SparseNet();n.load_state_dict(torch.load(plan['models'][str(seed)]['path'],map_location='cpu',weights_only=False)['model']);ev=NativeEvaluator(n);agents=[FusedSearch(q,60000,8,2,value_evaluator=ev) for q in ps]
 for a,q in zip(agents,ps):q.packer=a.packed_observation
 for index,row in enumerate(json.loads((R/'development.json').read_text())):
  assert time.time()<plan['deadline'];s=State()
  for m in row['prefix']:play(s,Move(*m) if m else None,validate=False)
  if s.done:continue
  obs,qs=agents[0].packed_observation(s);saved=[x.copy() for x in obs];args=collate([obs],'cpu')
  with torch.inference_mode():expected,v=ps[0].model(*args)
  exp=expected[0];rank=exp.argsort(descending=True).numpy();vals=[];errors=[]
  for mode in range(4):
   out,nv,profile=ps[1].kernel.forward(*obs,mode,True);a=torch.from_numpy(out);order=a.argsort(descending=True).numpy();size=min(8,len(order));errors.append({'max_abs':float(np.max(abs(out-exp.numpy()))) if len(out) else 0,'value_error':abs(nv-v.item()),'rank_equal':bool(np.array_equal(rank,order)),'top8_order_equal':bool(np.array_equal(rank[:size],order[:size])),'top8_set_equal':set(rank[:size])==set(order[:size]),'internal':profile})
  for x,y in zip(obs,saved):assert np.array_equal(x,y),'input mutation'
  micro=[[] for _ in range(5)]
  if index%8==0:
   for j in range(36):
    for k in (range(5) if j%2 else reversed(range(5))):
     t=time.perf_counter()
     with torch.inference_mode():
      if k==0:ps[0].model(*args)
      else:ps[1].kernel.forward(*obs,k-1)
     if j>=5:micro[k].append(time.perf_counter()-t)
  search=[];comparison=[]
  if index%16==0:
   timings=[[] for _ in range(5)]
   for j in range(36):
    for k in (range(5) if j%2 else reversed(range(5))):
     t=time.perf_counter();agents[k].act(s,random.Random(751214));dt=time.perf_counter()-t
     if j>=5:timings[k].append(dt)
   search=[stats(x) for x in timings]
   comparison=[{'move_equal':a.stats['selected_move']==agents[0].stats['selected_move'],'nodes_equal':a.stats['nodes']==agents[0].stats['nodes'],'nodes':a.stats['nodes'],'root_order_equal':a.stats.get('root_moves')==agents[0].stats.get('root_moves')} for a in agents]
  rows.append({'seed':seed,'index':index,'phase':row['phase'],'legal':len(qs),'variants':errors,'micro':[stats(x) if x else None for x in micro],'search':search,'comparison':comparison});
  if index%40==0:print(seed,index,flush=True)
(R/'measurement.json').write_text(json.dumps({'rows':rows,'seconds':time.perf_counter()-start,'variants':['TorchScript-fused','native-direct-scalar','native-reuse-scalar','native-direct-vector','native-reuse-vector'],'warmup':5,'repeats':31,'affinity':list(os.sched_getaffinity(0)),'threads':1,'note':'Native uses ordered float accumulation, libm/libmvec tanh; not torch bit-exact. Reuse variant preserves its own direct accumulation order but not Torch BLAS reduction.'},indent=2))
print('done',len(rows),time.perf_counter()-start)
