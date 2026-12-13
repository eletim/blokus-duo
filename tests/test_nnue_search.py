import copy,random
import numpy as np
import torch
from blokus.engine import State,legal_moves,play
from blokus.nnue_cpu import SparseNet,IncrementalEvaluator
from blokus.nnue_search import IncrementalSearch
from blokus.choice_search import ChoiceSearch
from blokus.g10_frozen import load

def test_search_same_candidates_and_completed_result():
 torch.set_num_threads(1);torch.manual_seed(7)
 policy,_=load();s=State();r=random.Random(7)
 for _ in range(16):
  qs=legal_moves(s);play(s,r.choice(qs).move if qs else None,validate=False)
 net=SparseNet();torch.nn.init.normal_(net.head[-1].weight,std=.01);ev=IncrementalEvaluator(net)
 a=ChoiceSearch(policy,10000,8,2,value_evaluator=ev)
 b=IncrementalSearch(policy,10000,8,2,value_evaluator=ev)
 assert a.act(s,random.Random(7))==b.act(s,random.Random(7))
 assert a.stats['depth']==b.stats['depth']==2
 assert a.stats['root_moves']==b.stats['root_moves']
 np.testing.assert_allclose(a.stats['root_scores'],b.stats['root_scores'],atol=1e-4)
 assert b.stats['policy_seconds']>0 and b.stats['value_seconds']>0
