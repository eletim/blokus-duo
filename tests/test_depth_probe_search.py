"""Synthetic states verify instrumentation and incomplete-iteration semantics."""
import random
import torch
from blokus.engine import State
from blokus.depth_probe_search import DepthProbeSearch
from blokus.choice_search import ChoiceSearch
from blokus.margin_network import terminal_margin
from scripts.komi4_width8_next import pair

def test_terminal_depth_is_not_nominal_cap_and_legacy_agrees():
 torch.set_num_threads(1);policy,_=pair(1751401);s=State(remaining=[1,0],last=[None,1])
 a=DepthProbeSearch(policy,10000,8,48,value_evaluator=terminal_margin)
 b=ChoiceSearch(policy,10000,8,6,value_evaluator=terminal_margin)
 assert a.act(s,random.Random(1))==b.act(s,random.Random(1))
 assert a.stats['depth']==48
 assert a.stats['completed_max_visited_ply']<48
 assert a.stats['terminal_visits']>0
 assert a.stats['root_scores']==b.stats['root_scores']

def test_forced_pass_bypasses_search():
 policy,_=pair(1751401);a=DepthProbeSearch(policy,500,8,48,value_evaluator=terminal_margin)
 assert a.act(State(remaining=[0,1]),random.Random(1)) is None
 assert a.stats['forced_pass'] and a.stats['max_visited_ply']==a.stats['depth']==0

def test_timeout_keeps_last_complete_iteration(monkeypatch):
 import blokus.depth_probe_search as mod
 policy,_=pair(1751401);s=State(remaining=[3,3]);calls=[0]
 def value(z):calls[0]+=1;return terminal_margin(z)
 a=DepthProbeSearch(policy,10000,8,2,value_evaluator=value);expected=a.act(s,random.Random(1));limit=calls[0];clock=[0.];calls[0]=0
 def late(z):
  calls[0]+=1
  if calls[0]>limit:clock[0]=2.
  return terminal_margin(z)
 monkeypatch.setattr(mod.time,'perf_counter',lambda:clock[0])
 b=DepthProbeSearch(policy,1000,8,48,value_evaluator=late)
 assert b.act(s,random.Random(1))==expected
 assert b.stats['timed_out'] and b.stats['depth']==2
 assert b.stats['root_scores']==a.stats['root_scores']
 assert len(b.stats['iteration_metrics'])==1
