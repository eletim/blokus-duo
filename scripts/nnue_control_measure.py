"""New common fixed-work ablation. Never modifies any earlier measurement."""
import sys,os,json,time,random,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch,numpy as np
from blokus.engine import State,Move,play
from blokus.g10_frozen import load
from blokus.nnue_cpu import SparseNet
from blokus.nnue_fast import NativeEvaluator
from blokus.nnue_fused import FusedSearch
from blokus.nnue_integrated import IntegratedSearch
from blokus.nnue_native_control import NativeControlSearch,ControlPolicyKernel
from blokus.nnue_conv_adapter import ConvPolicy
R=Path('artifacts/nnue-native-control');assert not (R/'measurement.json').exists();plan=json.load(open(R/'plan.json'));torch.set_num_threads(1)
# Do not contaminate the continuing campaign with common-benchmark CPU contention.
while json.load(open('artifacts/nnue-integrated/status.json'))['stage']!='computation-complete':
 assert time.time()<plan['deadline'];time.sleep(15)
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});start=time.perf_counter();rows=[]
def st(v):return {'median_us':float(np.median(v))*1e6,'p95_us':float(np.percentile(v,95))*1e6}
for seed in [1751401,1751402,1751403]:
 p,_=load(seed);ps=[ConvPolicy(p,1) for _ in range(5)];n=SparseNet();n.load_state_dict(torch.load(plan['models'][str(seed)]['path'],map_location='cpu',weights_only=False)['model']);ev=NativeEvaluator(n)
 agents=[FusedSearch(ps[0],60000,8,2,value_evaluator=ev),IntegratedSearch(ps[1],60000,8,2,value_evaluator=ev,integration_mode=4)]+[NativeControlSearch(ps[i+1],60000,8,2,value_evaluator=ev,control_mode=i) for i in [1,2,3]]
 for a,q in zip(agents,ps):q.packer=a.packed_observation
 kernels=[ControlPolicyKernel(p.model,1,False),ControlPolicyKernel(p.model,1,True)]
 for index,row in enumerate(json.load(open(R/'development.json'))):
  assert time.time()<plan['deadline'];s=State()
  for m in row['prefix']:play(s,Move(*m) if m else None,validate=False)
  if s.done:continue
  obs,qs=agents[1].packed_observation(s);snap=[x.copy() for x in obs];other,oq=agents[-1].packed_observation(s)
  assert qs==oq and all(np.array_equal(x,y) for x,y in zip(snap,other)),('observation',seed,index)
  ref=ps[1].kernel.forward(*obs,3);got=kernels[-1].forward(*other,3);assert np.array_equal(ref[0],got[0]) and ref[1]==got[1],('logit',seed,index)
  order=torch.from_numpy(ref[0]).argsort(descending=True).tolist()
  for a in agents[2:]:assert a.rank(got[0],min(8,len(order)))==order[:8] and a.rank(got[0],len(order))==order,('rank',seed,index)
  search=[];comparison=[];micro={};stats=[]
  if index%8==0:
   fns=[lambda:agents[1].rank(ref[0],min(8,len(order))),lambda:agents[3].rank(got[0],min(8,len(order))),lambda:kernels[0].forward(*obs,3),lambda:kernels[1].forward(*obs,3)];ts=[[] for _ in fns]
   for j in range(36):
    for k in (range(4) if j%2 else reversed(range(4))):
     t=time.perf_counter();fns[k]();dt=time.perf_counter()-t
     if j>=5:ts[k].append(dt)
   micro={k:st(v) for k,v in zip(['full_rank','bounded_rank','old_dense','simd_dense'],ts)}
  if index%16==0:
   ts=[[] for _ in agents]
   for j in range(36):
    for k in (range(5) if j%2 else reversed(range(5))):
     t=time.perf_counter();agents[k].act(s,random.Random(951216));dt=time.perf_counter()-t
     if j>=5:ts[k].append(dt)
   search=[st(x) for x in ts]
   for a in agents:
    c={key:a.stats.get(key)==agents[1].stats.get(key) for key in ['selected_move','nodes','root_moves','visits','cutoffs','cache_hits','nn_policy_calls','nn_value_calls']};c['score_max_error']=max([abs(x-y) for x,y in zip(a.stats.get('root_scores',[]),agents[1].stats.get('root_scores',[]))] or [0]);assert all(c[k] for k in c if k!='score_max_error') and c['score_max_error']<=.002,(seed,index,c);comparison.append(c);stats.append(dict(a.stats))
  rows.append({'seed':seed,'index':index,'phase':row['phase'],'legal':len(qs),'logits_bit_equal':True,'rank_equal':True,'search':search,'comparison':comparison,'micro':micro,'stats':stats})
  if index%64==0:print(seed,index,flush=True)
names=['previous-conv','integrated','native-map','bounded-rank','dense-simd'];sums=[sum(r['search'][i]['median_us'] for r in rows if r['search']) for i in range(5)]
out=dict(rows=rows,seconds=time.perf_counter()-start,names=names,sum_median_us=sums,speed_vs_integrated=[sums[1]/x for x in sums],warmup=5,repeats=31,threads=1,affinity=list(os.sched_getaffinity(0)),load=os.getloadavg())
(R/'measurement.json').write_text(json.dumps(out,indent=2));print(names,sums,out['speed_vs_integrated'])
