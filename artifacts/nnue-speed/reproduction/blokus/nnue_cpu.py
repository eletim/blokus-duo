"""Blokus-specific sparse accumulator evaluator. No external engine code/weights.

Absolute-colour features keep turn changes cheap. Outputs mover-perspective
terminal points including second-player komi 4; terminal values are exact.
"""
import numpy as np
import torch
from torch import nn

FEATURES = 483
WIDTH = 128
HEAD = 32
KOMI = 4

def bits(mask):
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask -= low

def categorical(s):
    return [434 + p * 22 + (21 if s.last[p] is None else s.last[p]) for p in range(2)] + [478 + s.turn, 480 + min(s.passes, 2)]

def indices(s):
    return [p * 196 + i for p in range(2) for i in bits(s.boards[p])] + [392 + p * 21 + i for p in range(2) for i in bits(s.remaining[p])] + categorical(s)

def point_base(s):
    return (s.score(0) - s.score(1) - KOMI) * (1 if s.turn == 0 else -1)

class SparseNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(FEATURES, WIDTH)
        self.bias = nn.Parameter(torch.zeros(WIDTH))
        self.head = nn.Sequential(nn.Linear(WIDTH, HEAD), nn.ReLU(), nn.Linear(HEAD, 1))
        nn.init.normal_(self.embedding.weight, std=.02)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, dense, base):
        acc = dense @ self.embedding.weight + self.bias
        return base + 32 * self.head(torch.clamp(acc, 0, 1)).squeeze(-1)

class IncrementalEvaluator:
    def __init__(self, net):
        self.w = net.embedding.weight.detach().cpu().numpy().copy()
        self.bias = net.bias.detach().cpu().numpy().copy()
        self.h1 = net.head[0].weight.detach().cpu().numpy().copy()
        self.b1 = net.head[0].bias.detach().cpu().numpy().copy()
        self.h2 = net.head[2].weight.detach().cpu().numpy().copy()
        self.b2 = net.head[2].bias.detach().cpu().numpy().copy()

    def full(self, s):
        return self.bias + self.w[indices(s)].sum(axis=0)

    def update(self, parent, child, accumulator):
        # Only changed board cells, remaining pieces, and categorical scalars.
        # Neither legal moves nor mobility features are constructed here.
        out = accumulator.copy()
        for p in range(2):
            for field, offset in [('boards', p * 196), ('remaining', 392 + p * 21)]:
                before, after = getattr(parent, field)[p], getattr(child, field)[p]
                for i in bits(before ^ after):
                    out += self.w[offset + i] if after >> i & 1 else -self.w[offset + i]
        before, after = categorical(parent), categorical(child)
        for a, b in zip(before, after):
            if a != b:
                out -= self.w[a]
                out += self.w[b]
        return out

    def value(self, s, accumulator):
        base = point_base(s)
        if s.done:
            return float(base)
        h = np.maximum(self.h1 @ np.clip(accumulator, 0, 1) + self.b1, 0)
        return float(base + 32 * (self.h2 @ h + self.b2).item())

    def __call__(self, s):
        return self.value(s, self.full(s))
