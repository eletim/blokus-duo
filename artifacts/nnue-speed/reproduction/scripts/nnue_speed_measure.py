"""Fixed development microbenchmark and full-depth search ablation, no games."""
import os,sys,json,time,random,copy,cProfile,pstats,io
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,torch
from blokus.engine import State,Move,play,legal_moves
from blokus.g10_frozen import load
from blokus.nnue_cpu import SparseNet,IncrementalEvaluator
from blokus.nnue_fast import NativeEvaluator,fast_child
from blokus.ppo_policy import collate
import blokus.nnue_search as search
R=Path('artifacts/nnue-speed')
def measure(fn):
 for _ in range(5):fn()
 values=[]
 for _ in range(31):
  t=time.perf_counter_ns();fn();values.append((time.perf_counter_ns()-t)/1000)
 return {'median_us':float(np.median(values)),'p95_us':float(np.percentile(values,95))}
def main():
 assert not (R/'stage1.json').exists();torch.set_num_threads(1);os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});plan=json.loads((R/'plan.json').read_text());net=SparseNet();net.load_state_dict(torch.load(plan['models']['1751401']['path'],weights_only=False,map_location='cpu')['model']);old=IncrementalEvaluator(net);native=NativeEvaluator(net);policy,_=load();rows=[];maxerr=0.;original=search.child;prof=cProfile.Profile()
 for i,row in enumerate(json.loads((R/'development.json').read_text())):
  s=State()
  for m in row['prefix']:play(s,Move(*m) if m else None,validate=False)
  acc=old.full(s);nacc=native.full(s);np.testing.assert_allclose(acc,nacc,atol=2e-6,rtol=1e-5);maxerr=max(maxerr,abs(old.value(s,acc)-native.value(s,nacc)));qs=legal_moves(s);d={'index':i,'phase':row['phase'],'legal':len(qs)}
  for name,fn in [('full_python',lambda:old.full(s)),('full_native',lambda:native.full(s)),('head_python',lambda:old.value(s,acc)),('head_native',lambda:native.value(s,nacc)),('legal_python',lambda:legal_moves(s))]:d[name]=measure(fn)
  if not s.done:
   m=qs[0].move if qs else None;c=original(s,m);fc=fast_child(s,m);assert vars(c)==vars(fc);np.testing.assert_allclose(old.update(s,c,acc),native.update(s,c,nacc),atol=3e-6,rtol=1e-5)
   for name,fn in [('copy_old',lambda:original(s,m)),('copy_fast',lambda:fast_child(s,m)),('delta_python',lambda:old.update(s,c,acc)),('delta_native',lambda:native.update(s,c,nacc)),('observation',lambda:policy._observation(s))]:d[name]=measure(fn)
   obs,_=policy._observation(s);packed=collate([obs],'cpu')
   with torch.inference_mode():d['policy_forward']=measure(lambda:policy.model(*packed))
   # Fixed depth2, ample deadline: compare identical completed work and root ranking.
   agents=[]
   for name,ev,clone in [('old',old,original),('clone',old,fast_child),('native',native,fast_child)]:
    search.child=clone;agent=search.IncrementalSearch(policy,60000,8,2,value_evaluator=ev)
    t=time.perf_counter();prof.enable() if name=='old' else None;chosen=agent.act(s,random.Random(751214));prof.disable();elapsed=time.perf_counter()-t
    d[name+'_search']={'seconds':elapsed,'stats':agent.stats};agents.append((chosen,agent.stats))
   assert all(a[0]==agents[0][0] for a in agents)
   if not agents[0][1]['forced_pass']:
    for a in agents[1:]:np.testing.assert_allclose(a[1]['root_scores'],agents[0][1]['root_scores'],atol=.002,rtol=1e-5);assert a[1]['root_moves']==agents[0][1]['root_moves'];assert a[1]['nodes']==agents[0][1]['nodes']
  rows.append(d);print(i,flush=True)
 search.child=original;assert maxerr<.002;out={'rows':rows,'max_value_error':maxerr,'cpu_affinity':list(os.sched_getaffinity(0)),'threads':1,'warmup':5,'micro_repeats':31,'fixed_search_repeats':1,'fixed_search_depth':2,'search_note':'old search instrumented with cProfile; do not use its wall time as an unbiased speed denominator. Repeat unprofiled for final ablation.'};(R/'stage1.json').write_text(json.dumps(out,indent=2));buf=io.StringIO();pstats.Stats(prof,stream=buf).sort_stats('cumtime').print_stats(40);(R/'profile.txt').write_text(buf.getvalue())
if __name__=='__main__':main()
