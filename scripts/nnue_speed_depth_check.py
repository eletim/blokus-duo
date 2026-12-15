"""Additional deeper deterministic semantic check, no performance selection."""
import sys,json,random
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch,numpy as np
from blokus.engine import State,Move,play
from blokus.g10_frozen import load
from blokus.nnue_cpu import SparseNet,IncrementalEvaluator
from blokus.nnue_fast import NativeEvaluator
from blokus.nnue_policy_fast import CachedPolicy
from blokus.nnue_speed_reference import IncrementalSearch as Old
from blokus.nnue_speed_search import IncrementalSearch as Fast
R=Path('artifacts/nnue-speed');assert not (R/'depth4-check.json').exists();torch.set_num_threads(1);plan=json.loads((R/'plan.json').read_text());checks=[]
for seed in [1751401,1751402,1751403]:
 p,_=load(seed);n=SparseNet();n.load_state_dict(torch.load(plan['models'][str(seed)]['path'],map_location='cpu',weights_only=False)['model']);fp=CachedPolicy(p)
 for i,row in enumerate(json.loads((R/'development.json').read_text())):
  if i%6:continue
  s=State()
  for m in row['prefix']:play(s,Move(*m) if m else None,validate=False)
  if s.done:continue
  a=Old(p,60000,8,4,value_evaluator=IncrementalEvaluator(n));b=Fast(fp,60000,8,4,value_evaluator=NativeEvaluator(n));a.act(s,random.Random(751214));b.act(s,random.Random(751214));assert a.stats['selected_move']==b.stats['selected_move'];assert a.stats.get('root_moves')==b.stats.get('root_moves')
  err=max([abs(x-y) for x,y in zip(a.stats.get('root_scores',[]),b.stats.get('root_scores',[]))] or [0]);assert err<.002
  checks.append({'seed':seed,'index':i,'max_point_error':err,'old_nodes':a.stats['nodes'],'fast_nodes':b.stats['nodes'],'same_nodes':a.stats['nodes']==b.stats['nodes'],'old_visited':a.stats.get('visited_max_ply',0),'fast_visited':b.stats.get('visited_max_ply',0)});print(seed,i,flush=True)
(R/'depth4-check.json').write_text(json.dumps({'checks':checks,'all_moves_orders_equal':True},indent=2))
