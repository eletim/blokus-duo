"""Random trajectories, undo-by-parent preservation, depth4 and time boundary checks."""
import sys,os,json,time,random,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch,numpy as np
from blokus.engine import State,Move,play,legal_moves,is_legal
from blokus.g10_frozen import load
from blokus.nnue_cpu import SparseNet,point_base
from blokus.nnue_fast import NativeEvaluator
from blokus.nnue_policy_fast import CachedPolicy
from blokus.nnue_fused_policy import FusedPolicy
from blokus.nnue_speed_search import IncrementalSearch as Fast
from blokus.nnue_fused import FusedSearch
R=Path('artifacts/nnue-fused');assert not (R/'validation.json').exists();torch.set_num_threads(1);os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});plan=json.loads((R/'plan.json').read_text());rows=[];traj=[];maxerr=0.;start=time.perf_counter()
for seed in [1751401,1751402,1751403]:
 p,_=load(seed);cp=CachedPolicy(p);fp=FusedPolicy(p);net=SparseNet();net.load_state_dict(torch.load(plan['models'][str(seed)]['path'],map_location='cpu',weights_only=False)['model']);ev=NativeEvaluator(net);f=FusedSearch(fp,60000,8,4,value_evaluator=ev);fp.packer=f.packed_observation;old=Fast(cp,60000,8,4,value_evaluator=ev)
 for game in range(8):
  s=State();acc=ev.full(s);rng=random.Random(75121433+seed+game);count=0
  while not s.done:
   a,qs=p._observation(s);b,bs=f.packed_observation(s);assert qs==bs
   for aa,bb in zip(a,b):assert np.array_equal(aa,bb)
   cp.cache=None;fp.cache=None;al=cp.infer(s)[0];bl=fp.infer(s)[0];assert torch.equal(al,bl);assert torch.equal(al.argsort(descending=True),bl.argsort(descending=True))
   m=rng.choice(qs).move if qs else None;parent=copy.deepcopy(s);ca=acc.copy();child,nacc,v=f.transition(s,m,acc);assert s==parent;np.testing.assert_array_equal(acc,ca);expected=copy.deepcopy(s);play(expected,m,validate=False);assert child==expected
   np.testing.assert_allclose(nacc,ev.full(child),atol=8e-6,rtol=0);err=abs(v-ev.value(child,nacc));maxerr=max(maxerr,err);assert err<.002;s=child;acc=nacc;count+=1
  assert f.evaluate_state(s)==point_base(s);traj.append({'seed':seed,'game':game,'plies':count})
  try:f.transition(s,None,acc);raise AssertionError('terminal accepted')
  except ValueError:pass
 for i,row in enumerate(json.loads(Path('artifacts/nnue-speed/development.json').read_text())):
  if i%6:continue
  s=State()
  for m in row['prefix']:play(s,Move(*m) if m else None,validate=False)
  if s.done:continue
  old.act(s,random.Random(71));f.act(s,random.Random(71));assert old.stats['selected_move']==f.stats['selected_move'];assert old.stats['nodes']==f.stats['nodes'];assert old.stats.get('root_moves')==f.stats.get('root_moves')
  if old.stats.get('root_scores'):np.testing.assert_allclose(old.stats['root_scores'],f.stats['root_scores'],atol=.002,rtol=0)
  rows.append({'seed':seed,'index':i,'old':old.stats,'fused':f.stats})
 print(seed,'passed',flush=True)
(R/'validation.json').write_text(json.dumps({'success':True,'trajectories':traj,'depth4':rows,'max_point_error':maxerr,'seconds':time.perf_counter()-start,'terminal_invalid_transition_rejected':True,'policy_exact':True},indent=2))
