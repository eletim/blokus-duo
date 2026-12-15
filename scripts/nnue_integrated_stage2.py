"""Seq82 exact bridge/rank/integrated ablation, new common development set."""
import sys,os,json,time,random
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch,numpy as np
from blokus.engine import State,Move,play
from blokus.g10_frozen import load
from blokus.nnue_cpu import SparseNet
from blokus.nnue_fast import NativeEvaluator
from blokus.nnue_fused import FusedSearch
from blokus.nnue_integrated import IntegratedSearch,IntegratedPolicyKernel
from blokus.nnue_conv_adapter import ConvPolicy
R=Path('artifacts/nnue-integrated');assert not (R/'measurement-stage2.json').exists();torch.set_num_threads(1);os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});start=time.perf_counter();plan=json.load(open(R/'plan.json'));rows=[]
def st(v):return {'median_us':float(np.median(v))*1e6,'p95_us':float(np.percentile(v,95))*1e6}
for seed in [1751401,1751402,1751403]:
 p,_=load(seed);ps=[ConvPolicy(p,1) for _ in range(5)];n=SparseNet();n.load_state_dict(torch.load(plan['models'][str(seed)]['path'],map_location='cpu',weights_only=False)['model']);ev=NativeEvaluator(n)
 agents=[FusedSearch(ps[0],60000,8,2,value_evaluator=ev)]+[IntegratedSearch(ps[i],60000,8,2,value_evaluator=ev,integration_mode=i) for i in [1,2,3,4]]
 for a,q in zip(agents,ps):q.packer=a.packed_observation
 kernel=IntegratedPolicyKernel(p.model,1)
 for index,row in enumerate(json.load(open(R/'development.json'))):
  assert time.time()<plan['deadline'];s=State()
  for m in row['prefix']:play(s,Move(*m) if m else None,validate=False)
  if s.done:continue
  obs,qs=agents[0].packed_observation(s);snap=[x.copy() for x in obs];other,oq=agents[2].packed_observation(s)
  for variant in agents[2:]:
   packed,pqs=variant.packed_observation(s)
   assert qs==pqs and all(np.array_equal(x,y) for x,y in zip(snap,packed)),('observation',seed,index)
  ref=ps[0].kernel.forward(*obs,3);got=kernel.forward(*other,3);assert np.array_equal(ref[0],got[0]) and ref[1]==got[1],('logit',seed,index)
  order=torch.from_numpy(ref[0]).argsort(descending=True).tolist();assert agents[2].rank(got[0],len(order))==order,('rank',seed,index)
  search=[];comparison=[];micro={}
  if index%8==0:
   fns=[lambda:torch.from_numpy(ref[0]).argsort(descending=True).cpu().tolist()[:8],lambda:agents[2].rank(got[0],min(8,len(order))),lambda:ps[0].kernel.forward(*obs,3),lambda:kernel.forward(*other,3)];ts=[[] for _ in fns]
   for j in range(36):
    for k in (range(4) if j%2 else reversed(range(4))):
     t=time.perf_counter();fns[k]();dt=time.perf_counter()-t
     if j>=5:ts[k].append(dt)
   micro={k:st(v) for k,v in zip(['torch_rank','native_rank_checked_wrapper','previous_kernel','raw_kernel_checked_wrapper'],ts)}
  if index%16==0:
   ts=[[] for _ in agents]
   for j in range(36):
    for k in (range(5) if j%2 else reversed(range(5))):
     t=time.perf_counter();agents[k].act(s,random.Random(821216));dt=time.perf_counter()-t
     if j>=5:ts[k].append(dt)
   search=[st(x) for x in ts]
   for a in agents:
    c={key:a.stats.get(key)==agents[0].stats.get(key) for key in ['selected_move','nodes','root_moves','visits','cutoffs','cache_hits']};c['score_max_error']=max([abs(x-y) for x,y in zip(a.stats.get('root_scores',[]),agents[0].stats.get('root_scores',[]))] or [0]);assert all(c[k] for k in c if k!='score_max_error') and c['score_max_error']<=.002,(seed,index,c);comparison.append(c)
  rows.append({'seed':seed,'index':index,'phase':row['phase'],'legal':len(qs),'logits_bit_equal':True,'rank_equal':True,'search':search,'comparison':comparison,'micro':micro})
  if index%64==0:print(seed,index,flush=True)
(R/'measurement-stage2.json').write_text(json.dumps({'rows':rows,'seconds':time.perf_counter()-start,'names':['previous-conv','native-rank','integrated','adjacency','grouped'],'warmup':5,'repeats':31,'threads':1,'affinity':list(os.sched_getaffinity(0)),'load':os.getloadavg()},indent=2));print('complete',len(rows))
