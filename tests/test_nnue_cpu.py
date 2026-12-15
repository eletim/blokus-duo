import copy
import random
import numpy as np
import torch
from blokus.engine import State, legal_moves, play
from blokus.nnue_cpu import SparseNet, IncrementalEvaluator, indices, FEATURES, point_base

def test_incremental_make_unmake_turn_pass_terminal():
    torch.manual_seed(71)
    net = SparseNet()
    torch.nn.init.normal_(net.head[-1].weight, std=.1)
    ev = IncrementalEvaluator(net)
    rng = random.Random(71)
    observed_pass = False
    for _ in range(3):
        s = State()
        acc = ev.full(s)
        while not s.done:
            parent, old = copy.deepcopy(s), acc.copy()
            moves = legal_moves(s)
            m = rng.choice(moves).move if moves else None
            observed_pass |= m is None
            play(s, m, validate=False)
            acc = ev.update(parent, s, acc)
            np.testing.assert_allclose(acc, ev.full(s), atol=2e-6, rtol=2e-5)
            np.testing.assert_allclose(ev.update(s, parent, acc), old, atol=2e-6, rtol=2e-5)
            dense = torch.zeros(1, FEATURES)
            dense[0, indices(s)] = 1
            if not s.done:
                with torch.no_grad(): expected = net(dense, torch.tensor([point_base(s)])).item()
                assert abs(ev.value(s, acc) - expected) < 2e-4
            else:
                assert ev.value(s, acc) == point_base(s)
    assert observed_pass

def test_pure_turn_flip_and_feature_bounds():
    ev = IncrementalEvaluator(SparseNet())
    s = State(); t = copy.deepcopy(s); t.turn = 1
    np.testing.assert_allclose(ev.update(s, t, ev.full(s)), ev.full(t), atol=2e-6)
    assert len(indices(s)) == len(set(indices(s)))
    assert max(indices(s)) < FEATURES
