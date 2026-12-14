import random,copy,json
from pathlib import Path
import numpy as np
import torch
from blokus.engine import State,legal_moves,play
from blokus.nnue_cpu import SparseNet,IncrementalEvaluator
from blokus.nnue_fast import NativeEvaluator,fast_child

def test_incremental_random_trajectories():
 torch.set_num_threads(1);plan=json.loads(Path('artifacts/nnue-speed/plan.json').read_text());rng=random.Random(751215)
 for seed,row in plan['models'].items():
  net=SparseNet();net.load_state_dict(torch.load(row['path'],map_location='cpu',weights_only=False)['model']);old=IncrementalEvaluator(net);new=NativeEvaluator(net)
  for game in range(8):
   s=State();acc=new.full(s)
   while not s.done:
    qs=legal_moves(s);m=rng.choice(qs).move if qs else None;before=copy.deepcopy(s);child=fast_child(s,m);ref=copy.deepcopy(s);play(ref,m,validate=False)
    assert vars(s)==vars(before) and vars(child)==vars(ref)
    nxt=new.update(s,child,acc);np.testing.assert_allclose(nxt,old.full(child),atol=8e-6,rtol=2e-5)
    assert abs(new.value(child,nxt)-old(child))<.002
    s,acc=child,nxt
   assert new.value(s,acc)==old(s)
