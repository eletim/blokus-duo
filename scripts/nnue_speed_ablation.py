"""Unprofiled repeated fixed-work measurements and policy equivalence gates."""
import sys,json,random,time,os,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,torch
from blokus.engine import State,Move,play
from blokus.g10_frozen import load
from blokus.nnue_cpu import SparseNet,IncrementalEvaluator
from blokus.nnue_fast import NativeEvaluator,fast_child
from blokus.nnue_policy_fast import FactoredPolicy,traced
from blokus.ppo_policy import collate
import blokus.nnue_search as search
R=Path('artifacts/nnue-speed')
def main():
 assert not (R/'ablation.json').exists();torch.set_num_threads(1);os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});plan=json.loads((R/'plan.json').read_text());rows=json.loads((R/'development.json').read_text());states=[]
 for row in rows:
  s=State()
  for m in row['prefix']:play(s,Move(*m) if m else None,validate=False)
  states.append(s)
 gates=[];measure=[];original=search.child
 for seed in [1751401,1751402,1751403]:
  policy,_=load(seed);model=policy.model;example=collate([policy._observation(State())[0]],'cpu');jit=traced(model,example);fact=traced(FactoredPolicy(model),example);valid={'jit':True,'factored':True};error={'jit':0.,'factored':0.}
  with torch.inference_mode():
   for s in states:
    if s.done:continue
    args=collate([policy._observation(s)[0]],'cpu');a,_=model(*args)
    for name,m in [('jit',jit),('factored',fact)]:
     b,_=m(*args);error[name]=max(error[name],float((a-b).abs().max()));valid[name]&=bool(torch.equal(a.argsort(descending=True),b.argsort(descending=True)))
  gates.append({'seed':seed,'exact_rank':valid,'max_logit_error':error});print(gates[-1],flush=True)
  if seed!=1751401:continue
  net=SparseNet();net.load_state_dict(torch.load(plan['models'][str(seed)]['path'],map_location='cpu',weights_only=False)['model']);old=IncrementalEvaluator(net);native=NativeEvaluator(net)
  variants=[('old',old,original,model),('clone',old,fast_child,model),('native',native,fast_child,model)]
  if valid['jit']:variants.append(('jit',native,fast_child,jit))
  if valid['factored']:variants.append(('factored',native,fast_child,fact))
  for i,s in enumerate(states):
   if s.done:continue
   references=None;entry={'index':i,'phase':rows[i]['phase'],'variants':{}}
   for name,ev,clone,pm in variants:
    policy.model=pm;search.child=clone;agent=search.IncrementalSearch(policy,60000,8,2,value_evaluator=ev);samples=[]
    for j in range(36):
     t=time.perf_counter();move=agent.act(s,random.Random(751214));elapsed=time.perf_counter()-t
     if j>=5:samples.append(elapsed)
    evidence=(move,agent.stats.get('root_moves'),agent.stats.get('root_scores'),agent.stats['nodes'])
    if references is None:references=evidence
    else:
     assert evidence[:2]==references[:2],(i,name)
     if evidence[2] is not None:np.testing.assert_allclose(evidence[2],references[2],atol=.002,rtol=1e-5)
     assert evidence[3]==references[3],(i,name,'nodes')
    entry['variants'][name]={'median_seconds':float(np.median(samples)),'p95_seconds':float(np.percentile(samples,95)),'nodes':agent.stats['nodes'],'depth':agent.stats['depth']}
   measure.append(entry);print(seed,i,flush=True)
  policy.model=model
 search.child=original;(R/'ablation.json').write_text(json.dumps({'policy_gates':gates,'rows':measure,'warmup':5,'repeats':31,'depth':2,'threads':1,'affinity':list(os.sched_getaffinity(0))},indent=2))
if __name__=='__main__':main()
