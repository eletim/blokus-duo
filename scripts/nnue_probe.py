import copy,json,random,time
from pathlib import Path
import numpy as np
import torch
from blokus.engine import State,play,legal_moves
from blokus.g10_frozen import load,verify
from blokus.nnue_cpu import SparseNet,IncrementalEvaluator,FEATURES,indices,point_base
from blokus.nnue_search import IncrementalSearch
from blokus.choice_search import ChoiceSearch
p=Path('artifacts/cpu-nnue/probe.json');p.parent.mkdir(parents=True,exist_ok=True)
assert not p.exists(),'completed probe must not be repeated'
torch.set_num_threads(1);torch.manual_seed(71);rng=random.Random(71)
verify();policy,old=load();net=SparseNet();ev=IncrementalEvaluator(net)
s=State();states=[]
while not s.done:
 if len(states)<3 and sum(x.bit_count() for x in s.boards)>= [24,60,110][len(states)]:states.append(copy.deepcopy(s))
 qs=legal_moves(s);play(s,rng.choice(qs).move if qs else None,validate=False)
rows=[]
for state in states:
 row={'occupied':sum(x.bit_count() for x in state.boards)}
 for name,v in [('g10',old),('nnue',ev)]:
  v(state);t=time.perf_counter()
  for _ in range(100):v(state)
  row[name+'_full_us']=(time.perf_counter()-t)*1e4
 for name,cls,v in [('g10',ChoiceSearch,old),('nnue',IncrementalSearch,ev)]:
  a=cls(policy,500,8,6,value_evaluator=v);a.act(state,random.Random(1));row[name+'_search']=a.stats
 rows.append(row)
x=torch.zeros(1024,FEATURES);x[:,indices(states[0])]=1;y=torch.zeros(1024);base=torch.ones(1024);opt=torch.optim.Adam(net.parameters(),lr=.001)
t=time.perf_counter()
for _ in range(100):
 opt.zero_grad();loss=((net(x,base)-y)/32).square().mean();loss.backward();opt.step()
result={'rows':rows,'train_100_updates_1024_seconds':time.perf_counter()-t,'parameters':sum(p.numel() for p in net.parameters()),'dtype':'float32','cpu_threads':1,'probe_teacher_games':0,'description':'untrained NNUE performance only, no strength conclusion; synthetic updates discarded'}
p.write_text(json.dumps(result,indent=2));print(json.dumps(result))
