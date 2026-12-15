import json,random,copy
from pathlib import Path
import numpy as np
import torch
from blokus.engine import State,legal_moves,is_legal,play
from blokus.g10_frozen import load
from blokus.nnue_cpu import SparseNet,point_base
from blokus.nnue_fast import NativeEvaluator
from blokus.nnue_native_control import NativeControlSearch
from blokus.nnue_conv_adapter import ConvPolicy

def test_native_control_timeout_and_terminal():
 torch.set_num_threads(1);plan=json.loads(Path('artifacts/nnue-integrated/plan.json').read_text());policy,_=load();fp=ConvPolicy(policy,1);n=SparseNet();n.load_state_dict(torch.load(plan['models']['1751401']['path'],map_location='cpu',weights_only=False)['model']);ev=NativeEvaluator(n);f=NativeControlSearch(fp,.001,8,6,value_evaluator=ev,integration_mode=4,control_mode=3);fp.packer=f.packed_observation;s=State();before=copy.deepcopy(s);m=f.act(s,random.Random(7));assert s==before and is_legal(s,m) and f.stats['fallback'];acc=ev.full(s)
 c,out,v=f.transition(s,m,acc);assert s==before;np.testing.assert_array_equal(acc,ev.full(s));np.testing.assert_allclose(out,ev.full(c),atol=8e-6,rtol=0)
 s.passes=2;assert f.evaluate_state(s)==point_base(s)
 try:f.transition(s,None,acc)
 except ValueError:pass
 else:raise AssertionError('terminal transition accepted')

def test_native_control_invalid_config():
 for kw in [{'budget_ms':0},{'width':0},{'max_depth':3},{'prune':False}]:
  try:NativeControlSearch(None,**kw)
  except ValueError:pass
  else:raise AssertionError('invalid settings accepted')

def test_native_control_rank_adversarial():
 torch.set_num_threads(1);plan=json.loads(Path('artifacts/nnue-native-control/plan.json').read_text());p,_=load();q=ConvPolicy(p,1);n=SparseNet();n.load_state_dict(torch.load(plan['models']['1751401']['path'],map_location='cpu',weights_only=False)['model']);a=NativeControlSearch(q,500,8,6,value_evaluator=NativeEvaluator(n),control_mode=3);rng=np.random.default_rng(95)
 for count in [1,2,8,9,17,257,4096]:
  for kind in range(8):
   vals=rng.normal(size=count).astype(np.float32)
   if kind%2:vals=np.round(vals,kind%3)
   if kind==2:vals[:]=0
   if kind==4 and count>8:vals[8:]=-100 # ties below a unique selected prefix
   for width in sorted(set([1,min(2,count),min(8,count),min(16,count),count])):
    assert a.rank(vals,width)==torch.from_numpy(vals).argsort(descending=True).tolist()[:width]
 for v in [np.array([np.nan],np.float32),np.array([np.inf],np.float32)]:
  try:a.rank(v,1)
  except ValueError:pass
  else:raise AssertionError('nonfinite accepted')
