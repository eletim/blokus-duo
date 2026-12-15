import sys,os,json,random,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch,numpy as np
from blokus.engine import State,Move,play,legal_moves
from blokus.g10_frozen import load
from blokus.nnue_cpu import SparseNet
from blokus.nnue_fast import NativeEvaluator
from blokus.nnue_policy_fast import CachedPolicy
from blokus.nnue_speed_search import IncrementalSearch
from blokus.nnue_fused import FusedSearch
R=Path('artifacts/nnue-fused');torch.set_num_threads(1);os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});plan=json.loads((R/'plan.json').read_text());rows=[];start=time.perf_counter()
for seed in [1751401,1751402,1751403]:
 p,_=load(seed);cp=CachedPolicy(p);n=SparseNet();n.load_state_dict(torch.load(plan['models'][str(seed)]['path'],map_location='cpu',weights_only=False)['model']);ev=NativeEvaluator(n);f=FusedSearch(cp,60000,8,2,value_evaluator=ev);ref=IncrementalSearch(cp,60000,8,2,value_evaluator=ev)
 for i,row in enumerate(json.loads(Path('artifacts/nnue-speed/development.json').read_text())):
  s=State()
  for m in row['prefix']:play(s,Move(*m) if m else None,validate=False)
  if s.done:continue
  m=ref.act(s,random.Random(751214));v=f.act(s,random.Random(751214));assert m==v,(seed,i,'move');assert f.stats['nodes']==ref.stats['nodes'],(seed,i,'nodes',f.stats,ref.stats);assert f.stats.get('root_moves')==ref.stats.get('root_moves')
  if ref.stats.get('root_scores'):np.testing.assert_allclose(f.stats['root_scores'],ref.stats['root_scores'],atol=.002,rtol=0)
  q=f.probe(s,m);c=State(s.boards.copy(),s.remaining.copy(),s.last.copy(),s.turn,s.passes);play(c,m,validate=False);assert c==q['child'];np.testing.assert_allclose(q['accumulator'],ev.update(s,c,ev.full(s)),atol=8e-6,rtol=0)
  rows.append({'seed':seed,'index':i,'nodes':f.stats['nodes'],'old_ms':ref.stats['elapsed_ms'],'fused_ms':f.stats['elapsed_ms']})
 print(seed,'pass',flush=True)
(R/'fused-first-check.json').write_text(json.dumps({'rows':rows,'seconds':time.perf_counter()-start},indent=2));print('all pass')
