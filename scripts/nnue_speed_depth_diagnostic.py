"""Separate fixed-state cap diagnostic; not matches or selection."""
import sys,os,json,time,random
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from blokus.engine import State,Move,play
from blokus.g10_frozen import load
from blokus.nnue_cpu import SparseNet,IncrementalEvaluator
from blokus.nnue_fast import NativeEvaluator
from blokus.nnue_policy_fast import CachedPolicy
from blokus.nnue_speed_reference import IncrementalSearch as Old
from blokus.nnue_speed_search import IncrementalSearch as Fast
R=Path('artifacts/nnue-speed')
def main():
 assert json.loads((R/'status.json').read_text())['stage']=='computation-complete';assert not (R/'depth-diagnostic.json').exists();torch.set_num_threads(1);os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});start=time.perf_counter();plan=json.loads((R/'plan.json').read_text());p,_=load();n=SparseNet();n.load_state_dict(torch.load(plan['models']['1751401']['path'],map_location='cpu',weights_only=False)['model']);fp=CachedPolicy(p);oe=IncrementalEvaluator(n);fe=NativeEvaluator(n);rows=[]
 for i,row in enumerate(json.loads((R/'development.json').read_text())):
  s=State()
  for m in row['prefix']:play(s,Move(*m) if m else None,validate=False)
  if s.done:continue
  for name,cls,policy,ev in [('old',Old,p,oe),('fast',Fast,fp,fe)]:
   for cap in [6,48]:
    assert time.time()<plan['deadline'];a=cls(policy,500,8,cap,value_evaluator=ev);a.act(s,random.Random(751214));rows.append({'index':i,'phase':row['phase'],'variant':name,'cap':cap,'stats':a.stats});print(i,name,cap,flush=True)
 (R/'depth-diagnostic.json').write_text(json.dumps({'rows':rows,'seconds':time.perf_counter()-start,'seed':1751401,'budget_ms':500,'threads':1,'affinity':list(os.sched_getaffinity(0)),'note':'Known development states, one wall-clock run/condition, not independent test or policy selection; nominal completed depth differs from actual visited ply at terminal/TT.'},indent=2))
if __name__=='__main__':main()
