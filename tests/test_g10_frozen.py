import copy
import random
import math
import numpy as np
import pytest
from blokus import g10_frozen as f
from blokus.engine import State, legal_moves, play
from blokus.margin_network import terminal_margin


def test_fixed_identity_and_tamper_detection(monkeypatch):
 m=f.verify()
 assert m['representative_seed']==1751401
 assert set(m['models'])=={'1751401','1751402','1751403'}
 assert m['models']['1751401']['sha256']=='87901e2564006ca70548006f628426afda11f134be4a38d0369961cd61207d7b'
 original=f.sha
 monkeypatch.setattr(f,'sha',lambda p:'changed' if str(p).endswith('choice_search.py') else original(p))
 with pytest.raises(ValueError,match='frozen file changed'):f.verify()


@pytest.mark.parametrize('seed',f.SEEDS)
def test_all_seeds_load_native_matches_python_and_legal_search(seed):
 from blokus.ppo_policy import observe
 policy,value=f.load(seed)
 s=State()
 # Fixed saved-free deterministic diagnostic position; no research game regeneration.
 for _ in range(8):play(s,legal_moves(s)[0].move,validate=True)
 native,moves=policy._observation(s);python,reference=observe(s,channels=4)
 assert [q.move for q in moves]==[q.move for q in reference]
 for a,b in zip(native,python):np.testing.assert_allclose(a,b,rtol=0,atol=1e-6)
 assert math.isfinite(value(s))
 agent=f.search((policy,value));move=agent.act(s,random.Random(1))
 assert move in [q.move for q in legal_moves(s)]
 assert agent.width==8 and agent.max_depth==6 and agent.budget_ms==500
 assert all(math.isfinite(v) for v in agent.stats.get('root_scores',[]))
 # Explicit terminal handling, no second addition of komi.
 t=State();t.passes=2
 assert value(t)==terminal_margin(t)==-4
 t.turn=1;assert value(t)==4


def test_forced_pass_and_budget_contract():
 pair=f.load();s=State();s.remaining=[0,0]
 agent=f.search(pair);assert agent.act(s,random.Random(1)) is None
 assert agent.stats['forced_pass']
 play(s,None,validate=True);play(s,None,validate=True);assert s.done
 for budget in (100,500,2000):assert f.search(pair,budget).budget_ms==budget
 with pytest.raises(ValueError):f.search(pair,5000)
