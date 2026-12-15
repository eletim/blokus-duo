import json,random,copy
from pathlib import Path
import numpy as np
import torch
from blokus.engine import State,legal_moves,is_legal,play
from blokus.g10_frozen import load
from blokus.nnue_cpu import SparseNet,point_base
from blokus.nnue_fast import NativeEvaluator
from blokus.nnue_fused import FusedSearch
from blokus.nnue_fused_policy import FusedPolicy

def test_fused_timeout_and_terminal():
 torch.set_num_threads(1);plan=json.loads(Path('artifacts/nnue-fused/plan.json').read_text());policy,_=load();fp=FusedPolicy(policy);n=SparseNet();n.load_state_dict(torch.load(plan['models']['1751401']['path'],map_location='cpu',weights_only=False)['model']);ev=NativeEvaluator(n);f=FusedSearch(fp,.001,8,6,value_evaluator=ev);fp.packer=f.packed_observation;s=State();before=copy.deepcopy(s);m=f.act(s,random.Random(7));assert s==before and is_legal(s,m) and f.stats['fallback'];acc=ev.full(s)
 c,out,v=f.transition(s,m,acc);assert s==before;np.testing.assert_array_equal(acc,ev.full(s));np.testing.assert_allclose(out,ev.full(c),atol=8e-6,rtol=0)
 s.passes=2;assert f.evaluate_state(s)==point_base(s)
 try:f.transition(s,None,acc)
 except ValueError:pass
 else:raise AssertionError('terminal transition accepted')

def test_fused_invalid_config():
 for kw in [{'budget_ms':0},{'width':0},{'max_depth':3},{'prune':False}]:
  try:FusedSearch(None,**kw)
  except ValueError:pass
  else:raise AssertionError('invalid settings accepted')
