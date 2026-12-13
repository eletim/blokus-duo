"""Frozen-model, bounded depth comparison. Never writes to earlier campaigns."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse,copy,fcntl,hashlib,json,random,time,multiprocessing as mp
from pathlib import Path
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import torch
from blokus.engine import State,Move,play,SIZES
from blokus.depth_probe_search import DepthProbeSearch
from blokus.choice_search import ChoiceSearch
from scripts.komi4_width8_next import read,write,sha,raw,state_hash,pair,net,prefix,Gen4Komi,init_worker,baseline
R=Path('artifacts/komi4-depth');PREV=Path('artifacts/komi4-width8-next')
def event(stage,**kw):
 d=dict(at=time.time(),stage=stage,**kw)
 with (R/'operations.jsonl').open('a') as f:f.write(json.dumps(d)+'\n')
 write(R/'status.json',d);print(json.dumps(d),flush=True)
def deadline():return datetime.fromisoformat(read(R/'plan.json')['hard_stop_utc'].replace('Z','+00:00')).timestamp()
def replay(moves):
 s=State()
 for m in moves:play(s,Move(*m) if m is not None else None,validate=False)
 return s
def prepare():
 if (R/'tasks.json').exists():
  assert read(R/'preflight.json')['tasks_sha256']==sha(R/'tasks.json');return
 assert not (R/'games').exists(),'Do not refreeze after games'
 torch.set_num_threads(1);t0=time.time();plan=read(R/'plan.json');sources=[];known=set()
 # Existing metadata and historical evaluation caches, read only.
 paths=[Path('artifacts/komi4-scale/old-state-hashes.json.gz'),PREV/'historical-evaluation-keys.json.gz']
 paths+=list(Path('artifacts').glob('komi4-*/features/*.json'))
 for p in paths:
  d=read(p);known.update(d['keys'] if isinstance(d,dict) else d);sources.append(dict(path=str(p),sha256=sha(p)))
 # Latest evaluation traces are not yet in the historical cache.
 n=0
 for p in sorted((PREV/'games').glob('*.json.gz')):
  d=read(p)
  if d['task']['split']=='train':continue
  s=State()
  for ply,m in enumerate(d['moves']):
   if ply>=len(d['prefix']):known.add(state_hash(s))
   play(s,Move(*m) if m is not None else None,validate=False)
  n+=1
  if n%4096==0:print('read existing evaluation records',n,flush=True)
 write(R/'forbidden-start-keys.json.gz',sorted(known))
 openings=[];rejected=[];seen=set();policy=pair(plan['seeds'][0])[0]
 for i in range(4096):
  if time.time()>=deadline():raise RuntimeError('deadline before preparation complete')
  spec=dict(prefix_seed=1857000000+i,prefix_plies=[8,10,12][i%3],opening='uniform-legal' if i%4==0 else 'policy-top16-uniform')
  s,moves=prefix(spec,policy);k=state_hash(s)
  if k in known or k in seen or s.done:
   rejected.append(dict(attempt=i,key=k));continue
  seen.add(k);openings.append(dict(group=f'depth-{len(openings):03}',moves=moves,state_sha256=k,**spec))
  if len(openings)==128:break
 assert len(openings)==128
 write(R/'openings.json',openings);tasks=[]
 # Fixed shuffled order within each common opening balances conditions over runtime.
 for opening in openings+[dict(group='standard-diagnostic',moves=[],prefix_seed=1857999999)]:
  block=[]
  for seed in plan['seeds']:
   for seat in plan['seats']:
    for opp in plan['opponents']:
     for cond in plan['conditions']:
      block.append(dict(id=f"{opening['group']}-{seed}-{seat}-{opp['id']}-{cond['id']}",group=opening['group'],seed=seed,seat=seat,opponent=opp,condition=cond,prefix=opening['moves'],rng_seed=opening['prefix_seed'],split='standard' if not opening['moves'] else 'main'))
  random.Random(185757+len(tasks)).shuffle(block);tasks+=block
 assert len(tasks)==6192
 write(R/'tasks.json',tasks)
 write(R/'preflight.json',dict(success=True,at=time.time(),seconds=time.time()-t0,old_state_count=len(known),latest_evaluation_records=n,sources=sources,forbidden_sha256=sha(R/'forbidden-start-keys.json.gz'),openings_sha256=sha(R/'openings.json'),tasks_sha256=sha(R/'tasks.json'),plan_sha256=sha(R/'plan.json'),rejected=rejected,new_groups=128,shared_start_states=0,meaning='Complete evaluated start states excluded against historical teacher/evaluation states. Common empty board and early partial opening ancestry are unavoidable and are not independent samples. All post-prefix intersections audited after matches; no result-driven replacement.'))
 event('prepared',completed=0,total=6192,main_total=6144)
def game(t):
 path=R/'games'/(t['id']+'.json.gz');part=R/'partial'/(t['id']+'.json.gz');plan=read(R/'plan.json');mh=sha(baseline(t['seed']))
 assert mh==plan['models'][str(t['seed'])]
 if path.exists():
  d=read(path);assert d['task']==t and d['model_sha256']==mh;return t['id']
 policy,v=pair(t['seed']);value=net(baseline(t['seed']));c=t['condition'];o=t['opponent']
 agents=[DepthProbeSearch(policy,c['ms'],8,c['cap'],value_evaluator=value),ChoiceSearch(policy,500,o['width'],6,value_evaluator=Gen4Komi(v) if o['id']=='gen4' else value)]
 rngs=[random.Random(t['rng_seed']+999+p) for p in (0,1)];moves=copy.deepcopy(t['prefix']);stats=[];elapsed=0.
 if part.exists():
  d=read(part);assert d['task']==t and d['model_sha256']==mh;moves=d['moves'];stats=d['stats'];elapsed=d['seconds']
  def tup(x):return tuple(tup(v) for v in x) if isinstance(x,list) else x
  for rng,state in zip(rngs,d['rng_states']):rng.setstate(tup(state))
 s=replay(moves);start=time.monotonic()
 while not s.done:
  if time.time()>=deadline():return None
  p=s.turn;a=agents[0 if p==t['seat'] else 1];m=a.act(s,rngs[p]);st=copy.deepcopy(a.stats)
  st.update(ply=len(moves),player=p,agent='candidate' if p==t['seat'] else o['id'],played_move=raw(m));stats.append(st);play(s,m,validate=True);moves.append(raw(m))
  write(part,dict(task=t,model_sha256=mh,moves=moves,stats=stats,seconds=elapsed+time.monotonic()-start,rng_states=[r.getstate() for r in rngs]))
 scores=[s.score(p) for p in (0,1)]
 write(path,dict(task=t,model_sha256=mh,prefix=t['prefix'],moves=moves,stats=stats,scores=scores,adjusted_first_margin=scores[0]-scores[1]-4,trace_sha256=hashlib.sha256(json.dumps(moves).encode()).hexdigest(),seconds=elapsed+time.monotonic()-start,completed_at=time.time()))
 part.unlink(missing_ok=True);return t['id']
def run():
 lock=(R/'.run.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert read(R/'preflight.json')['success'];tasks=read(R/'tasks.json');assert sha(R/'tasks.json')==read(R/'preflight.json')['tasks_sha256']
 assert sha(R/'plan.json')==read(R/'preflight.json')['plan_sha256']
 assert time.time()<deadline();remaining=[];done=0
 for t in tasks:
  p=R/'games'/(t['id']+'.json.gz')
  if p.exists():
   d=read(p);assert d['task']==t and d['model_sha256']==read(R/'plan.json')['models'][str(t['seed'])];done+=1
  else:remaining.append(t)
 started=time.time();event('running',completed=done,total=len(tasks),pid=os.getpid(),hard_stop=deadline())
 with ProcessPoolExecutor(max_workers=8,mp_context=mp.get_context('spawn'),initializer=init_worker) as pool:
  todo=iter(remaining);active={};last=0
  def submit():
   if time.time()>=deadline():return
   t=next(todo,None)
   if t is not None:active[pool.submit(game,t)]=t['id']
  for _ in range(8):submit()
  while active:
   completed,_=wait(active,timeout=20,return_when=FIRST_COMPLETED)
   for f in completed:
    active.pop(f)
    if f.result() is not None:done+=1
    submit()
   if time.time()-last>=30 or done==len(tasks):
    event('running',completed=done,total=len(tasks),active=list(active.values()),wall_seconds=time.time()-started,hard_stop=deadline());last=time.time()
 event('computation-complete' if done==len(tasks) else 'deadline-stopped',completed=done,total=len(tasks),wall_seconds=time.time()-started)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);args=p.parse_args()
 (prepare if args.action=='prepare' else run)()
