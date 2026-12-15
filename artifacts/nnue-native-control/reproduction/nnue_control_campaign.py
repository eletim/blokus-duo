"""Finite immutable evaluation of frozen speed implementation; no learning."""
import sys,os,json,time,random,copy,gzip,hashlib,fcntl
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from concurrent.futures import ProcessPoolExecutor,as_completed
import torch
from blokus.engine import State,Move,play,is_legal
from blokus.g10_frozen import load,info
from blokus.nnue_cpu import SparseNet,IncrementalEvaluator
from blokus.nnue_fast import NativeEvaluator
from blokus.nnue_policy_fast import CachedPolicy
from blokus.nnue_speed_search import IncrementalSearch as Previous
from blokus.nnue_fused import FusedSearch as PreviousConv
from blokus.nnue_integrated import IntegratedSearch as PreviousIntegrated
from blokus.nnue_native_control import NativeControlSearch as Fast
from blokus.nnue_fused_policy import FusedPolicy
from blokus.nnue_conv_adapter import ConvPolicy
from blokus.nnue_speed_reference import IncrementalSearch as Old
from blokus.choice_search import ChoiceSearch
R=Path('artifacts/nnue-native-control')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,d):
 p=Path(p);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2));tmp.replace(p)
def event(stage,**kw):
 d=dict(stage=stage,at=time.time(),pid=os.getpid(),**kw);write(R/'status.json',d)
 with (R/'operations.jsonl').open('a') as f:f.write(json.dumps(d)+'\n')
 print(json.dumps(d),flush=True)
def init():
 import multiprocessing
 torch.set_num_threads(1);cpus=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,{cpus[(multiprocessing.current_process()._identity[-1]-1)%min(8,len(cpus))]})
def run(t):
 p=R/'games'/f"{t['id']}.json.gz";assert not p.exists();plan=read(R/'plan.json');row=plan['models'][str(t['seed'])];assert sha(row['path'])==row['sha256'];policy,margin=load(t['seed']);net=SparseNet();net.load_state_dict(torch.load(row['path'],map_location='cpu',weights_only=False)['model']);fp=ConvPolicy(policy,1);fast=Fast(fp,500,8,t['max_depth'],value_evaluator=NativeEvaluator(net),integration_mode=4,control_mode=read(R/'implementation-selection.json')['control_mode']);fp.packer=fast.packed_observation
 if t['opponent']=='g10':other=ChoiceSearch(policy,500,8,6,value_evaluator=margin)
 else:
  op=ConvPolicy(policy,1);other=PreviousIntegrated(op,500,8,48,value_evaluator=NativeEvaluator(net),integration_mode=4);op.packer=other.packed_observation
 s=State();moves=copy.deepcopy(t['prefix']);rng=random.Random(t['rng']);stats=[]
 for m in moves:play(s,Move(*m) if m else None,validate=False)
 start=time.perf_counter()
 while not s.done:
  if time.time()>plan['deadline']:write(p.with_suffix('.partial.json'),{'task':t,'moves':moves,'stats':stats,'rng':rng.getstate()});raise TimeoutError('fixed deadline')
  agent=fast if s.turn==t['seat'] else other;m=agent.act(s,rng);assert is_legal(s,m);st=copy.deepcopy(agent.stats);st.update(player=s.turn,ply=len(moves));stats.append(st);play(s,m,validate=False);moves.append(None if m is None else [m.piece,m.orientation,m.row,m.col])
 d=dict(task=t,moves=moves,stats=stats,scores=[s.score(0),s.score(1)],adjusted_first_margin=s.score(0)-s.score(1)-4,model_sha256=row['sha256'],baseline=info(t['seed']),rng_final=rng.getstate(),seconds=time.perf_counter()-start,trace_sha256=hashlib.sha256(json.dumps(moves).encode()).hexdigest())
 tmp=p.with_suffix('.tmp')
 with gzip.open(tmp,'wt') as f:json.dump(d,f)
 tmp.replace(p);return str(p)
def main():
 assert not (R/'campaign-start.json').exists(),'No automatic rerun';assert (R/'implementation-selection.json').exists();lock=(R/'campaign.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 plan=read(R/'plan.json');selection=read(R/'implementation-selection.json');assert all(sha(p)==h for p,h in selection['files'].items());assert time.time()<plan['deadline'];(R/'games').mkdir(exist_ok=True);tasks=[]
 for i,row in enumerate(read(R/'openings.json')):
  for opponent in ['previous-integrated','g10']:
   for seed in [1751401,1751402,1751403]:
    for seat in [0,1]:tasks.append(dict(id=f'{i:03}-{opponent}-{seed}-{seat}',group=row['group'],prefix=row['prefix'],seed=seed,seat=seat,opponent=opponent,rng=9512160000+i*100+(seed-1751401)*2+seat,budget_ms=500,width=8,max_depth=48,komi_second=4))
 write(R/'tasks.json',tasks);write(R/'campaign-start.json',{'at':time.time(),'pid':os.getpid(),'plan_sha256':sha(R/'plan.json')});start=time.perf_counter()
 with ProcessPoolExecutor(max_workers=8,initializer=init) as pool:
  futures=[pool.submit(run,t) for t in tasks]
  for n,f in enumerate(as_completed(futures),1):
   f.result()
   if n%24==0:event('evaluation',completed=n,total=len(tasks),seconds=time.perf_counter()-start)
 event('computation-complete',completed=len(tasks),total=len(tasks),seconds=time.perf_counter()-start,audit_complete=False)
if __name__=='__main__':main()
