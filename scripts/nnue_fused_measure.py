"""Stage3 comparison, including native internal and Python-inclusive timings."""
import os,sys,json,time,random
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch,numpy as np
from blokus.engine import State,Move,play
from blokus.g10_frozen import load
from blokus.nnue_cpu import SparseNet,IncrementalEvaluator
from blokus.nnue_fast import NativeEvaluator,fast_child
from blokus.nnue_policy_fast import CachedPolicy
from blokus.nnue_fused_policy import FusedPolicy
from blokus.nnue_speed_search import IncrementalSearch as Fast
from blokus.nnue_search import IncrementalSearch as Old
from blokus.nnue_fused import FusedSearch
R=Path('artifacts/nnue-fused');assert not (R/'measurement.json').exists();torch.set_num_threads(1);os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});plan=json.loads((R/'plan.json').read_text());rows=[];start=time.perf_counter()
def stats(v):return {'median_us':float(np.median(v))*1e6,'p95_us':float(np.percentile(v,95))*1e6}
def measure(f):
 vals=[]
 for i in range(36):
  t=time.perf_counter();f();dt=time.perf_counter()-t
  if i>=5:vals.append(dt)
 return stats(vals)
for seed in [1751401,1751402,1751403]:
 p,_=load(seed);cp=CachedPolicy(p);fp=FusedPolicy(p);n=SparseNet();n.load_state_dict(torch.load(plan['models'][str(seed)]['path'],map_location='cpu',weights_only=False)['model']);ev=NativeEvaluator(n);oe=IncrementalEvaluator(n)
 old=Old(p,60000,8,2,value_evaluator=oe);fast=Fast(cp,60000,8,2,value_evaluator=ev);fused=FusedSearch(fp,60000,8,2,value_evaluator=ev);fp.packer=fused.packed_observation
 for index,row in enumerate(json.loads(Path('artifacts/nnue-speed/development.json').read_text())):
  s=State()
  for m in row['prefix']:play(s,Move(*m) if m else None,validate=False)
  if s.done:continue
  obs,qs=p._observation(s);fobs,fqs=fused.packed_observation(s)
  for x,y in zip(obs,fobs):assert np.array_equal(x,y),(seed,index,'observation')
  assert qs==fqs
  cp.cache=None;fp.cache=None;a=cp.infer(s)[0];b=fp.infer(s)[0];assert torch.equal(a,b),(seed,index,'logits');assert torch.equal(a.argsort(descending=True),b.argsort(descending=True))
  samples=[[],[],[]]
  for j in range(36):
   for k in ([0,1,2] if j%2 else [2,1,0]):
    agent=[old,fast,fused][k];t=time.perf_counter();agent.act(s,random.Random(751214));dt=time.perf_counter()-t
    if j>=5:samples[k].append(dt)
   for agent in [fast,fused]:
    assert old.stats['selected_move']==agent.stats['selected_move'],(seed,index,'move');assert old.stats['nodes']==agent.stats['nodes'],(seed,index,'nodes');assert old.stats.get('root_moves')==agent.stats.get('root_moves')
    if old.stats.get('root_scores'):np.testing.assert_allclose(old.stats['root_scores'],agent.stats['root_scores'],atol=.002,rtol=0)
  move=qs[0].move if qs else None;child=fast_child(s,move);acc=oe.full(s)
  kernels={}
  if seed==1751401:
   kernels={'old_refresh_head':measure(lambda:oe.value(s,oe.full(s))),'fast_refresh_head':measure(lambda:ev.value(s,ev.full(s))),'old_delta_head':measure(lambda:oe.value(child,oe.update(s,child,acc))),'fast_delta_head':measure(lambda:ev.value(child,ev.update(s,child,acc))),'fused_boundary_probe':measure(lambda:fused.probe(s,move,1)),'old_observation':measure(lambda:p._observation(s)),'fused_observation':measure(lambda:fused.packed_observation(s))}
   internal=fused.probe(s,move,1000);kernels['native_internal_refresh_head_us']=internal['refresh_head_seconds']*1000;kernels['native_internal_delta_head_us']=internal['delta_head_seconds']*1000
  rows.append({'seed':seed,'index':index,'phase':row['phase'],'legal':len(qs),'nodes':old.stats['nodes'],'search':{name:stats(v) for name,v in zip(['old','fast','fused'],samples)},'kernels':kernels});print(seed,index,flush=True)
(R/'measurement.json').write_text(json.dumps({'rows':rows,'seconds':time.perf_counter()-start,'warmup':5,'repeats':31,'threads':1,'affinity':list(os.sched_getaffinity(0)),'exact_policy':'observations/logits/rank byte equal','point_atol':.002,'notes':['native internal micro loops1000: refresh+head and delta+head separately','boundary probe includes both kernels, state conversion and returned diagnostic arrays; not a single-eval timing','search interleaved old/fast/fused and reverse','no new weights or final outcome selection']},indent=2))
print({name:sum(r['search'][name]['median_us'] for r in rows) for name in ['old','fast','fused']})
