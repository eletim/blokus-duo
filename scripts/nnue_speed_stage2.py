import sys,os,json,random,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch,numpy as np
from blokus.engine import State,Move,play
from blokus.nnue_cpu import SparseNet,IncrementalEvaluator
from blokus.nnue_fast import NativeEvaluator
from blokus.nnue_policy_fast import CachedPolicy
from blokus.nnue_search import IncrementalSearch as Old
from blokus.nnue_speed_search import IncrementalSearch as Fast
from blokus.g10_frozen import load
R=Path('artifacts/nnue-speed');assert not (R/'stage2.json').exists();torch.set_num_threads(1);os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});plan=json.loads((R/'plan.json').read_text());rows=[]
for seed in [1751401,1751402,1751403]:
 policy,_=load(seed);fastpolicy=CachedPolicy(policy);net=SparseNet();net.load_state_dict(torch.load(plan['models'][str(seed)]['path'],map_location='cpu',weights_only=False)['model']);old=Old(policy,60000,8,2,value_evaluator=IncrementalEvaluator(net));fast=Fast(fastpolicy,60000,8,2,value_evaluator=NativeEvaluator(net))
 for i,row in enumerate(json.loads((R/'development.json').read_text())):
  s=State()
  for m in row['prefix']:play(s,Move(*m) if m else None,validate=False)
  if s.done:continue
  samples=[[],[]];moves=[]
  # Alternate order to reduce thermal/order bias.
  for j in range(36):
   for k in ([0,1] if j%2 else [1,0]):
    a=[old,fast][k];t=time.perf_counter();m=a.act(s,random.Random(751214));dt=time.perf_counter()-t
    if j>=5:samples[k].append(dt)
   assert old.stats['selected_move']==fast.stats['selected_move'];assert old.stats['nodes']==fast.stats['nodes'];assert old.stats.get('root_moves')==fast.stats.get('root_moves')
   if old.stats.get('root_scores'):np.testing.assert_allclose(old.stats['root_scores'],fast.stats['root_scores'],atol=.002,rtol=1e-5)
  rows.append({'seed':seed,'index':i,'phase':row['phase'],'nodes':old.stats['nodes'],'old_median':float(np.median(samples[0])),'fast_median':float(np.median(samples[1])),'old_p95':float(np.percentile(samples[0],95)),'fast_p95':float(np.percentile(samples[1],95))});print(seed,i,flush=True)
(R/'stage2.json').write_text(json.dumps({'rows':rows,'correctness':'all moves/root orders/nodes identical, point tolerance .002','warmup':5,'repeats':31,'depth':2},indent=2))
