"""Research search: frozen ChoiceSearch candidate/order semantics, incremental leaves."""
import time,copy
import torch
from .engine import legal_moves,play
from .ppo_policy import collate
from .ppo_value_leaf import value_only
def key(s):return (tuple(s.boards),tuple(s.remaining),tuple(s.last),s.turn,s.passes)

def child(s,m):
 c=copy.deepcopy(s);play(c,m,validate=False);return c

class IncrementalSearch:
 def __init__(self,policy,budget_ms=500,width=4,max_depth=6,prune=True,value_evaluator=None):
  if budget_ms<=0 or width<1 or max_depth not in (2,4,6,48):raise ValueError('invalid limits')
  if value_evaluator is None:raise ValueError('point evaluator required')
  self.value_evaluator=value_evaluator;self.policy=policy;self.budget_ms=budget_ms;self.width=width;self.max_depth=max_depth;self.prune=prune;self.stats={}
 def act(self,s,rng):
  start=time.perf_counter();deadline=start+self.budget_ms/1000;tt={};pol={};leaves={};stats=dict(depth=0,nodes=0,nn_policy_calls=0,nn_value_calls=0,cache_hits=0,cutoffs=0,stages=[],fallback=True,forced_pass=False,policy_seconds=0.,value_seconds=0.,accumulator_seconds=0.)
  def check():
   if time.perf_counter()>=deadline:raise TimeoutError
  t0=time.perf_counter();initial_acc=self.value_evaluator.full(s);stats['accumulator_seconds']+=time.perf_counter()-t0
  def descend(z,m,acc):
   c=child(z,m);t0=time.perf_counter();a=self.value_evaluator.update(z,c,acc);stats['accumulator_seconds']+=time.perf_counter()-t0
   return c,a
  def value(z,acc):
   t0=time.perf_counter();v=self.value_evaluator.value(z,acc);stats['value_seconds']+=time.perf_counter()-t0;return v
  def evaluate(z,leaf,acc):
   check();stats['nodes']+=1;k=key(z)
   if z.done:return [],value(z,acc)
   if leaf:
    if k in leaves:stats['cache_hits']+=1;return [],leaves[k]
    stats['nn_value_calls']+=1;v=value(z,acc);check();leaves[k]=v;return [],v
   if k in pol:stats['cache_hits']+=1;return pol[k]
   t0=time.perf_counter();obs,qs=self.policy._observation(z)
   with torch.inference_mode():
    l,v=self.policy.model(*collate([obs],self.policy.device));order=l[0].argsort(descending=True).cpu().tolist();v=v.item()
   stats['policy_seconds']+=time.perf_counter()-t0;stats['nn_policy_calls']+=1;check();out=([qs[i].move for i in order[:self.width]] if qs else [None],v);pol[k]=out
   if self.value_evaluator is None:leaves[k]=v
   return out
  def visit(z,acc,d,alpha,beta):
   stats['visits']=stats.get('visits',0)+1;stats['visited_max_ply']=max(stats.get('visited_max_ply',0),iteration_depth-d)
   check();k=(key(z),d,self.width);a0,b0=alpha,beta
   if self.prune and k in tt:
    value,flag=tt[k];stats['cache_hits']+=1
    if flag=='EXACT':return value
    # Use bounds only for a proven cutoff; do not narrow the window.
    # Classification below therefore stays relative to the searched window.
    if flag=='LOWER' and value>=beta:return value
    if flag=='UPPER' and value<=alpha:return value
   moves,v=evaluate(z,not d,acc)
   if d and not z.done:
    v=-float('inf')
    for m in moves:
     q=-visit(*descend(z,m,acc),d-1,-beta,-alpha) if self.prune else -visit(*descend(z,m,acc),d-1,-float('inf'),float('inf'))
     v=max(v,q);alpha=max(alpha,v)
     if self.prune and alpha>=beta:stats['cutoffs']+=1;break
   if self.prune:tt[k]=(v,'UPPER' if v<=a0 else 'LOWER' if v>=b0 else 'EXACT')
   return v
  t0=time.perf_counter();selected=self.policy.act(s,rng);stats['policy_seconds']+=time.perf_counter()-t0
  if not legal_moves(s):stats['forced_pass']=True
  else:
   try:
    roots,_=evaluate(s,False,initial_acc)
    if selected not in roots:roots[-1]=selected
    stats['root_moves']=[None if m is None else [m.piece,m.orientation,m.row,m.col] for m in roots]
    stats['root_width']=len(roots);stats['internal_width']=self.width
    for d in range(2,self.max_depth+1,2):
     iteration_depth=d
     scores=[-visit(*descend(s,m,initial_acc),d-1,-float('inf'),float('inf')) for m in roots];check()
     selected=roots[max(range(len(roots)),key=scores.__getitem__)];stats.update(depth=d,root_scores=scores,fallback=False);stats['stages'].append(d);stats['completed_visited_max_ply']=stats.get('visited_max_ply',0)
   except TimeoutError:pass
  stats['selected_move']=None if selected is None else [selected.piece,selected.orientation,selected.row,selected.col]
  stats['elapsed_ms']=(time.perf_counter()-start)*1000;self.stats=stats;return selected
