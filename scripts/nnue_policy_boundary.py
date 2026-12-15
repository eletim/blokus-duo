"""Supplementary call/cache overhead and mismatched-rank diagnostics, no selection."""
import sys,json,time,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch,numpy as np
from blokus.engine import State,Move,play
from blokus.g10_frozen import load
from blokus.nnue_cpu import SparseNet
from blokus.nnue_fast import NativeEvaluator
from blokus.nnue_fused import FusedSearch
from blokus.nnue_fused_policy import FusedPolicy
from blokus.nnue_policy_adapter import NativePolicy
R=Path('artifacts/nnue-policy');assert not (R/'boundary.json').exists();torch.set_num_threads(1);os.sched_setaffinity(0,{max(os.sched_getaffinity(0))});plan=json.load(open(R/'plan.json'));dev=json.load(open(R/'development.json'));meas=json.load(open(R/'measurement.json'));out=[];examples=[]
def bench(fn):
 ts=[]
 for i in range(36):
  t=time.perf_counter();fn();dt=time.perf_counter()-t
  if i>=5:ts.append(dt*1e6)
 return {'median_us':float(np.median(ts)),'p95_us':float(np.percentile(ts,95))}
for seed in [1751401,1751402,1751403]:
 p,_=load(seed);ps=[FusedPolicy(p),NativePolicy(p,3)];n=SparseNet();n.load_state_dict(torch.load(plan['models'][str(seed)]['path'],map_location='cpu',weights_only=False)['model'])
 for q in ps:
  a=FusedSearch(q,500,8,6,value_evaluator=NativeEvaluator(n));q.packer=a.packed_observation
 bad={x['index'] for x in meas['rows'] if x['seed']==seed and not x['variants'][3]['rank_equal']};chosen=sorted(bad|set(range(0,len(dev),40)))
 for index in chosen:
  s=State()
  for m in dev[index]['prefix']:play(s,Move(*m) if m else None,validate=False)
  if s.done:continue
  logits=[];times=[]
  for q in ps:
   def uncached():q.cache=None;return q.infer(s)
   l=uncached()[0];logits.append(l.numpy().copy());times.append({'infer_uncached':bench(uncached),'infer_cached':bench(lambda:q.infer(s)),'rank':bench(lambda:l.argsort(descending=True).cpu().tolist())})
  out.append({'seed':seed,'index':index,'timings':times})
  if index in bad:
   order=[torch.from_numpy(x).argsort(descending=True).numpy() for x in logits];ix=np.flatnonzero(order[0]!=order[1]);examples.append({'seed':seed,'index':index,'changed_rank_positions':ix.tolist(),'reference_indices':order[0][ix].tolist(),'native_indices':order[1][ix].tolist(),'reference_logits':logits[0][order[0][ix]].tolist(),'native_logits':logits[1][order[0][ix]].tolist(),'top8_boundary_gap':float(logits[0][order[0][7]]-logits[0][order[0][8]]) if len(order[0])>8 else None})
(R/'boundary.json').write_text(json.dumps({'rows':out,'rank_examples':examples,'affinity':list(os.sched_getaffinity(0)),'note':'Supplementary timing on spare CPU while8worker final runs; not mixed into isolated selection ratios; new final untouched.'},indent=2));print(len(out),len(examples))
