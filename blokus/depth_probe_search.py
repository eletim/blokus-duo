"""Research-only instrumented ChoiceSearch; frozen candidate logic, expanded ply cap."""
import time,copy
import torch
from .engine import legal_moves,play
from .ppo_policy import collate
from .ppo_value_leaf import value_only
def key(s):return (tuple(s.boards),tuple(s.remaining),tuple(s.last),s.turn,s.passes)

def child(s,m):
 c=copy.deepcopy(s);play(c,m,validate=False);return c

class DepthProbeSearch:
 def __init__(self,policy,budget_ms=500,width=4,max_depth=6,prune=True,value_evaluator=None):
  if budget_ms<=0 or width<1 or (max_depth < 2 or max_depth > 64 or max_depth % 2):raise ValueError('invalid limits')
  if value_evaluator is None:raise ValueError('point evaluator required')
  self.value_evaluator=value_evaluator;self.policy=policy;self.budget_ms=budget_ms;self.width=width;self.max_depth=max_depth;self.prune=prune;self.stats={}
 def act(self,s,rng):
  start=time.perf_counter();deadline=start+self.budget_ms/1000;tt={};pol={};leaves={};stats=dict(depth=0,nodes=0,nn_policy_calls=0,nn_value_calls=0,cache_hits=0,cutoffs=0,stages=[],fallback=True,forced_pass=False, timed_out=False, observation_ms=0., policy_nn_ms=0., value_ms=0., fallback_ms=0., max_visited_ply=0, completed_max_visited_ply=0, terminal_visits=0, terminal_ply_hist={}, iteration_metrics=[])
  iteration=dict(max_ply=0,terminal_visits=0,nonterminal_leaf_visits=0)
  def check():
   if time.perf_counter()>=deadline:raise TimeoutError
  def evaluate(z,leaf):
   check();stats['nodes']+=1;k=key(z)
   if z.done:return [],self.value_evaluator(z)
   if leaf:
    if k in leaves:stats['cache_hits']+=1;return [],leaves[k]
    stats['nn_value_calls']+=1;t0=time.perf_counter();v=self.value_evaluator(z) if self.value_evaluator is not None else value_only(self.policy,z);stats['value_ms']+=(time.perf_counter()-t0)*1000;check();leaves[k]=v;return [],v
   if k in pol:stats['cache_hits']+=1;return pol[k]
   t0=time.perf_counter();obs,qs=self.policy._observation(z);stats['observation_ms']+=(time.perf_counter()-t0)*1000;t0=time.perf_counter()
   with torch.inference_mode():
    l,v=self.policy.model(*collate([obs],self.policy.device));order=l[0].argsort(descending=True).cpu().tolist();v=v.item()
   stats['policy_nn_ms']+=(time.perf_counter()-t0)*1000;stats['nn_policy_calls']+=1;check();out=([qs[i].move for i in order[:self.width]] if qs else [None],v);pol[k]=out
   if self.value_evaluator is None:leaves[k]=v
   return out
  def visit(z,d,alpha,beta,ply=1):
   check();stats["max_visited_ply"]=max(stats["max_visited_ply"],ply);iteration["max_ply"]=max(iteration["max_ply"],ply)
   if z.done:
    stats["terminal_visits"]+=1;iteration["terminal_visits"]+=1;h=stats["terminal_ply_hist"];h[str(ply)]=h.get(str(ply),0)+1
   elif not d:iteration["nonterminal_leaf_visits"]+=1
   k=(key(z),d,self.width);a0,b0=alpha,beta
   if self.prune and k in tt:
    value,flag=tt[k];stats['cache_hits']+=1
    if flag=='EXACT':return value
    # Use bounds only for a proven cutoff; do not narrow the window.
    # Classification below therefore stays relative to the searched window.
    if flag=='LOWER' and value>=beta:return value
    if flag=='UPPER' and value<=alpha:return value
   moves,v=evaluate(z,not d)
   if d and not z.done:
    v=-float('inf')
    for m in moves:
     q=-visit(child(z,m),d-1,-beta,-alpha,ply+1) if self.prune else -visit(child(z,m),d-1,-float('inf'),float('inf'),ply+1)
     v=max(v,q);alpha=max(alpha,v)
     if self.prune and alpha>=beta:stats['cutoffs']+=1;break
   if self.prune:tt[k]=(v,'UPPER' if v<=a0 else 'LOWER' if v>=b0 else 'EXACT')
   return v
  t0=time.perf_counter();selected=self.policy.act(s,rng);stats['fallback_ms']=(time.perf_counter()-t0)*1000
  if not legal_moves(s):stats['forced_pass']=True
  else:
   try:
    roots,_=evaluate(s,False)
    if selected not in roots:roots[-1]=selected
    stats['root_moves']=[None if m is None else [m.piece,m.orientation,m.row,m.col] for m in roots]
    stats['root_width']=len(roots);stats['internal_width']=self.width
    for d in range(2,self.max_depth+1,2):
     iteration=dict(max_ply=0,terminal_visits=0,nonterminal_leaf_visits=0)
     scores=[-visit(child(s,m),d-1,-float('inf'),float('inf')) for m in roots];check()
     selected=roots[max(range(len(roots)),key=scores.__getitem__)];stats.update(depth=d,root_scores=scores,fallback=False);stats['stages'].append(d);stats['completed_max_visited_ply']=iteration['max_ply'];stats['iteration_metrics'].append(dict(depth=d,**iteration))
   except TimeoutError:stats['timed_out']=True
  stats['selected_move']=None if selected is None else [selected.piece,selected.orientation,selected.row,selected.col]
  stats['pass_depth_convention']='a pass consumes one ply inside search; forced root pass bypasses search'
  stats['elapsed_ms']=(time.perf_counter()-start)*1000;self.stats=stats;return selected
