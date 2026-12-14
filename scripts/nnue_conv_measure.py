"""New common-condition comparison; never restores/replays prior measurements."""
import sys,os,json,time,random
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch,numpy as np
from blokus.engine import State,Move,play
from blokus.g10_frozen import load
from blokus.ppo_policy import collate
from blokus.nnue_cpu import SparseNet,IncrementalEvaluator
from blokus.nnue_fast import NativeEvaluator,fast_child
from blokus.nnue_speed_reference import IncrementalSearch as Old
from blokus.nnue_speed_search import IncrementalSearch as Fast
from blokus.nnue_policy_fast import CachedPolicy
from blokus.nnue_fused import FusedSearch
from blokus.nnue_fused_policy import FusedPolicy
from blokus.nnue_policy_adapter import NativePolicy
from blokus.nnue_conv_adapter import ConvPolicy
R=Path('artifacts/nnue-conv-depth');assert not (R/'measurement.json').exists();torch.set_num_threads(1);os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});start=time.perf_counter();plan=json.load(open(R/'plan.json'));rows=[]
names=['original-python','fast','fused','policy-native','conv-output-simd','conv-spatial-simd']
def st(v):return {'median_us':float(np.median(v))*1e6,'p95_us':float(np.percentile(v,95))*1e6}
def bench(fn):
 ts=[]
 for i in range(36):
  t=time.perf_counter();fn();dt=time.perf_counter()-t
  if i>=5:ts.append(dt)
 return st(ts)
for seed in [1751401,1751402,1751403]:
 p,_=load(seed);cp=CachedPolicy(p);fp=FusedPolicy(p);np_=NativePolicy(p,3);cs=[ConvPolicy(p,i) for i in [0,1]];n=SparseNet();n.load_state_dict(torch.load(plan['models'][str(seed)]['path'],map_location='cpu',weights_only=False)['model']);oe=IncrementalEvaluator(n);ev=NativeEvaluator(n)
 agents=[Old(p,60000,8,2,value_evaluator=oe),Fast(cp,60000,8,2,value_evaluator=ev)]+[FusedSearch(q,60000,8,2,value_evaluator=ev) for q in [fp,np_,*cs]]
 for a,q in zip(agents[2:],[fp,np_,*cs]):q.packer=a.packed_observation
 for index,row in enumerate(json.load(open(R/'development.json'))):
  assert time.time()<plan['deadline'];s=State()
  for m in row['prefix']:play(s,Move(*m) if m else None,validate=False)
  if s.done:continue
  obs,qs=agents[2].packed_observation(s);snap=[x.copy() for x in obs];args=collate([obs],'cpu')
  with torch.inference_mode():l,_=fp.model(*args)
  ref=l[0].numpy();latest=np_.kernel.forward(*obs,3)[0];rank=l[0].argsort(descending=True).numpy();errors=[]
  for q in cs:
   out,v,profile=q.kernel.forward(*obs,3,True);order=torch.from_numpy(out).argsort(descending=True).numpy();k=min(8,len(order));errors.append({'max_abs_vs_torch':float(np.max(abs(out-ref))),'max_abs_vs_latest':float(np.max(abs(out-latest))),'latest_bit_equal':bool(np.array_equal(latest,out)),'rank_equal':bool(np.array_equal(rank,order)),'top8_order_equal':bool(np.array_equal(rank[:k],order[:k])),'top8_set_equal':set(rank[:k])==set(order[:k]),'internal':profile})
  assert all(np.array_equal(x,y) for x,y in zip(obs,snap))
  micro={};search=[];comparison=[];evals={}
  if index%8==0:
   fns=[lambda:fp.model(*args),lambda:np_.kernel.forward(*obs,3),lambda:cs[0].kernel.forward(*obs,3),lambda:cs[1].kernel.forward(*obs,3)];ts=[[] for _ in fns]
   with torch.inference_mode():
    for j in range(36):
     for k in (range(4) if j%2 else reversed(range(4))):
      t=time.perf_counter();fns[k]();dt=time.perf_counter()-t
      if j>=5:ts[k].append(dt)
   micro={k:st(t) for k,t in zip(['torch','latest','output','spatial'],ts)}
  if index%16==0:
   ts=[[] for _ in agents]
   for j in range(36):
    for k in (range(6) if j%2 else reversed(range(6))):
     t=time.perf_counter();agents[k].act(s,random.Random(751214));dt=time.perf_counter()-t
     if j>=5:ts[k].append(dt)
   search=[st(x) for x in ts];comparison=[{'move_equal':a.stats['selected_move']==agents[0].stats['selected_move'],'nodes_equal':a.stats['nodes']==agents[0].stats['nodes'],'nodes':a.stats['nodes'],'root_order_equal':a.stats.get('root_moves')==agents[0].stats.get('root_moves')} for a in agents]
   if seed==1751401:
    m=qs[0].move if qs else None;child=fast_child(s,m);acc=oe.full(s)
    evals={'original_refresh':bench(lambda:oe.value(s,oe.full(s))),'original_delta':bench(lambda:oe.value(child,oe.update(s,child,acc))),'fast_refresh':bench(lambda:ev.value(s,ev.full(s))),'fast_delta':bench(lambda:ev.value(child,ev.update(s,child,acc))),'fused_refresh':bench(lambda:agents[2].kernel(s,m,acc,0)),'fused_delta':bench(lambda:agents[2].kernel(s,m,acc,1))}
  rows.append({'seed':seed,'index':index,'phase':row['phase'],'legal':len(qs),'variants':errors,'policy_micro':micro,'search':search,'comparison':comparison,'evaluators':evals})
  if index%40==0:print(seed,index,flush=True)
(R/'measurement.json').write_text(json.dumps({'rows':rows,'seconds':time.perf_counter()-start,'names':names,'warmup':5,'repeats':31,'threads':1,'affinity':list(os.sched_getaffinity(0)),'note':'One new common-condition experiment across all stages; ratios directly measured, not multiplied. Prepared-child old delta differs from fused transition-inclusive API.'},indent=2));print('complete',len(rows))
