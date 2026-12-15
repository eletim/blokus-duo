"""Random complete trajectories, depth4, tie semantics, ownership and rebuild gates."""
import sys,os,json,time,random,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch,numpy as np
from blokus.engine import State,Move,play,legal_moves,is_legal
from blokus.g10_frozen import load
from blokus.nnue_cpu import SparseNet,point_base
from blokus.nnue_fast import NativeEvaluator
from blokus.nnue_conv_adapter import ConvPolicy
from blokus.nnue_fused import FusedSearch
from blokus.nnue_integrated import IntegratedSearch
from blokus.nnue_native_control import NativeControlSearch,ControlPolicyKernel
R=Path('artifacts/nnue-native-control');assert not (R/'validation.json').exists();torch.set_num_threads(1);os.sched_setaffinity(0,{max(os.sched_getaffinity(0))});plan=json.load(open(R/'plan.json'));rows=[];traj=[];maxerr=0.;start=time.perf_counter();states=[];pass_count=0
for seed in [1751401,1751402,1751403]:
 p,_=load(seed);ps=[ConvPolicy(p,1) for _ in range(2)];net=SparseNet();net.load_state_dict(torch.load(plan['models'][str(seed)]['path'],map_location='cpu',weights_only=False)['model']);ev=NativeEvaluator(net);old=IntegratedSearch(ps[0],60000,8,4,value_evaluator=ev,integration_mode=4);f=NativeControlSearch(ps[1],60000,8,4,value_evaluator=ev,integration_mode=4,control_mode=3)
 for a,q in zip([old,f],ps):q.packer=a.packed_observation
 kernel=ControlPolicyKernel(p.model,1,True)
 for game in range(8):
  s=State();acc=ev.full(s);rng=random.Random(95121633+seed+game);count=0;prefix=[]
  while not s.done:
   a,qs=p._observation(s);b,bs=f.packed_observation(s);assert qs==bs and all(np.array_equal(aa,bb) for aa,bb in zip(a,b));saved=[x.copy() for x in b]
   al=ps[0].kernel.forward(*a,3);bl=kernel.forward(*b,3);assert np.array_equal(al[0],bl[0]) and al[1]==bl[1];assert f.rank(bl[0],len(bl[0]))==torch.from_numpy(al[0]).argsort(descending=True).tolist();assert f.rank(bl[0],min(8,len(bl[0])))==torch.from_numpy(al[0]).argsort(descending=True).tolist()[:8]
   assert all(np.array_equal(x,y) for x,y in zip(saved,b));out=bl[0].copy();kernel.forward(*b,3);assert np.array_equal(out,bl[0])
   bad=b[3].copy();bad[0,0]=197
   try:kernel.forward(*b[:3],bad,3);raise AssertionError('bad cell accepted')
   except ValueError:pass
   if not qs:pass_count+=1
   m=rng.choice(qs).move if qs else None;parent=copy.deepcopy(s);ca=acc.copy();child,nacc,v=f.transition(s,m,acc);assert s==parent;np.testing.assert_array_equal(acc,ca);expected=copy.deepcopy(s);play(expected,m,validate=False);assert child==expected
   np.testing.assert_allclose(nacc,ev.full(child),atol=8e-6,rtol=0);err=abs(v-ev.value(child,nacc));maxerr=max(maxerr,err);assert err<.002;s=child;acc=nacc;count+=1;prefix.append(None if m is None else [m.piece,m.orientation,m.row,m.col])
  assert f.evaluate_state(s)==point_base(s);traj.append({'seed':seed,'game':game,'plies':count,'moves':prefix});states.append({'prefix':prefix})
  for call in [lambda:f.transition(s,None,acc),lambda:f.packed_observation(s)]:
   try:call();raise AssertionError('terminal accepted')
   except ValueError:pass
 # explicit ties of different sizes trigger the exact Torch fallback
 for size in [1,8,17,33,257,1024]:
  vals=np.asarray([i%5 for i in range(size)],np.float32)
  assert f.rank(vals,size)==torch.from_numpy(vals).argsort(descending=True).tolist()
  for width in [1,min(8,size),size]:assert f.rank(vals,width)==torch.from_numpy(vals).argsort(descending=True).tolist()[:width]
 chosen=[(i,x) for i,x in enumerate(json.load(open(R/'development.json'))) if x['phase'] in ['middle','late']][::23][:10]
 for i,row in chosen:
  s=State()
  for m in row['prefix']:play(s,Move(*m) if m else None,validate=False)
  parent=copy.deepcopy(s);old.act(s,random.Random(82));f.act(s,random.Random(82));assert s==parent
  for key in ['selected_move','nodes','root_moves','visits','cache_hits','cutoffs']:assert old.stats.get(key)==f.stats.get(key),(seed,i,key)
  np.testing.assert_allclose(old.stats.get('root_scores',[]),f.stats.get('root_scores',[]),atol=.002,rtol=0)
  rows.append({'seed':seed,'index':i,'previous':old.stats,'integrated':f.stats})
 print(seed,'passed',flush=True)
(R/'validation.json').write_text(json.dumps({'success':True,'trajectories':traj,'depth4':rows,'max_point_error':maxerr,'pass_count':pass_count,'seconds':time.perf_counter()-start,'terminal_rejected':True,'policy_exact_to_previous':True,'rank_ties_exact':True,'input_output_parent_preserved':True},indent=2))
