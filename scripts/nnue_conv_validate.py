"""Additional depth4/terminal/exception/input-output ownership checks."""
import sys,json,random,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch,numpy as np
from blokus.engine import State,Move,play,is_legal
from blokus.g10_frozen import load
from blokus.nnue_cpu import SparseNet
from blokus.nnue_fast import NativeEvaluator
from blokus.nnue_fused import FusedSearch
from blokus.nnue_fused_policy import FusedPolicy
from blokus.nnue_policy_adapter import NativePolicy
from blokus.nnue_conv_adapter import ConvPolicy
R=Path('artifacts/nnue-conv-depth');assert not (R/'validation.json').exists();torch.set_num_threads(1);start=time.perf_counter();rows=[];plan=json.loads((R/'plan.json').read_text());dev=json.loads((R/'development.json').read_text())
for seed in [1751401,1751402,1751403]:
 p,_=load(seed);ps=[NativePolicy(p,3),ConvPolicy(p,1)];n=SparseNet();n.load_state_dict(torch.load(plan['models'][str(seed)]['path'],map_location='cpu',weights_only=False)['model']);agents=[FusedSearch(q,60000,8,4,value_evaluator=NativeEvaluator(n)) for q in ps]
 for a,q in zip(agents,ps):q.packer=a.packed_observation
 chosen=[x for x in dev if x['phase'] in ['middle','late']][::19][:16]+[x for x in dev if x['phase'] in ['pass','terminal']][:4]
 for i,row in enumerate(chosen):
  s=State()
  for m in row['prefix']:play(s,Move(*m) if m else None,validate=False)
  if s.done:
   for a in agents:
    try:a.packed_observation(s);raise AssertionError('terminal policy accepted')
    except ValueError:pass
   rows.append({'seed':seed,'index':i,'phase':'terminal','policy_rejected':True});continue
  before=(s.boards[:],s.remaining[:],s.last[:],s.turn,s.passes)
  moves=[a.act(s,random.Random(751214)) for a in agents];assert moves[0]==moves[1],(seed,i,'depth4 move')
  assert before==(s.boards[:],s.remaining[:],s.last[:],s.turn,s.passes)
  if not s.done:assert all(is_legal(s,m) for m in moves)
  if not s.done:
   obs,_=agents[0].packed_observation(s);snap=[x.copy() for x in obs];a=ps[1].kernel.forward(*obs,3)[0];saved=a.copy();ps[1].kernel.forward(*obs,3);assert np.array_equal(a,saved)
   assert all(np.array_equal(x,y) for x,y in zip(obs,snap))
   bad=obs[3].copy();bad[0,0]=197
   try:ps[1].kernel.forward(*obs[:3],bad,3);raise AssertionError('bad cell accepted')
   except ValueError:pass
  rows.append({'seed':seed,'index':i,'phase':row['phase'],'move_equal':True,'nodes_equal':agents[0].stats['nodes']==agents[1].stats['nodes']})
(R/'validation.json').write_text(json.dumps({'rows':rows,'seconds':time.perf_counter()-start,'source':'new independent development only; no final access','input_preservation':True,'output_ownership':True,'bad_cell_rejected':True},indent=2));print(len(rows))
