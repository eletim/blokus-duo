"""Finite, ledgered 5-generation research campaign; run once, preserve outputs."""
import copy,fcntl,gzip,hashlib,json,os,random,time
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np
import torch
from blokus.engine import State,Move,play
from blokus.nnue_cpu import indices,point_base,FEATURES
from nnue_data import ROOT,read,write,sha,state_hash
from nnue_game import run
from nnue_train import continue_fit,validation
SEEDS=[1751401,1751402,1751403]

def event(stage,**kw):
 d={'stage':stage,'at':time.time(),'pid':os.getpid(),**kw};write(ROOT/'status.json',d)
 with (ROOT/'operations.jsonl').open('a') as f:f.write(json.dumps(d)+'\n')
 print(json.dumps(d),flush=True)
def jobs(split,generation,openings,opponent='self',allseeds=False):
 tasks=[]
 for i,row in enumerate(openings):
  for seed in SEEDS if allseeds else [SEEDS[i%3]]:
   for seat in [0,1]:
    tasks.append({'id':f'{split}-g{generation}-{i:04}-{seed}-{seat}','split':split,'generation':generation,'group':row['group'],'prefix':row['prefix'],'seed':seed,'seat':seat,'rng':671300000+generation*100000+i*100+(seed-SEEDS[0])*2+seat,'opponent':opponent,'budget_ms':100 if split in ('train','validation') else 500,'depth':4 if split in ('train','validation') else 6,'noise':.15 if split=='train' else 0.})
 return tasks

def init_worker():
 import multiprocessing as mp
 torch.set_num_threads(1);cpus=sorted(os.sched_getaffinity(0));i=mp.current_process()._identity[-1]-1;os.sched_setaffinity(0,{cpus[i%min(8,len(cpus))]})

def run_stage(tasks,models,stage,deadline):
 paths=[];start=time.time()
 with ProcessPoolExecutor(max_workers=8,initializer=init_worker) as pool:
  pending={}
  for t in tasks:
   p=ROOT/'games'/(t['id']+'.json.gz')
   if p.exists():
    d=read(p);assert d['task']==t and d['model_sha256']==sha(models[t['seed']]);paths.append(str(p));continue
   if time.time()>deadline-60:raise TimeoutError('Fixed campaign deadline')
   pending[pool.submit(run,t,str(models[t['seed']]),str(p))]=str(p)
  for future in as_completed(pending):
   future.result();paths.append(pending[future])
   if len(paths)%32==0 or len(paths)==len(tasks):event(stage,completed=len(paths),total=len(tasks),seconds=time.time()-start)
 write(ROOT/(stage+'-timing.json'),{'wall_seconds':time.time()-start,'games':len(paths)})
 return sorted(paths)

def extract(paths,forbidden,seen_traces,output,target=None):
 # Reject whole opening pairs together. Deduplicate teacher positions globally.
 grouped={}
 for p in paths:
  d=read(p);grouped.setdefault(d['task']['group'],[]).append((p,d))
 rows=[];ys=[];bases=[];game=[];keys=set();accepted=[];excluded=[];traces=set()
 for group,pairs in sorted(grouped.items()):
  prepared=[];bad=None
  for p,d in pairs:
   tr=d['trace_sha256'];s=State();features=[]
   if tr in seen_traces or tr in traces or tr in [q[2] for q in prepared]:bad='duplicate trajectory';break
   for ply,m in enumerate(d['moves']):
    if ply>=len(d['task']['prefix']) and not s.done:
     k=state_hash(s)
     if k in forbidden:bad='reserved shared state';break
     features.append((k,indices(s),point_base(s),d['adjusted_first_margin']*(1 if s.turn==0 else -1)))
    play(s,Move(*m) if m else None,validate=False)
   if bad:break
   assert s.done and [s.score(0),s.score(1)]==d['scores']
   prepared.append((p,features,tr))
  if bad:excluded.append({'group':group,'reason':bad});continue
  if target and len(accepted)+len(prepared)>target:excluded.append({'group':group,'reason':'bounded unused reserve'});continue
  for p,features,tr in prepared:
   gid=len(accepted);accepted.append(p);traces.add(tr)
   for k,ix,b,y in features:
    if k in keys:continue
    keys.add(k);rows.append(ix);bases.append(b);ys.append(y);game.append(gid)
 if target and len(accepted)!=target:raise RuntimeError(f'Only {len(accepted)}/{target} unique teachers; do not enlarge reserve')
 x=np.zeros((len(rows),FEATURES),np.uint8)
 for i,ix in enumerate(rows):x[i,ix]=1
 np.savez_compressed(ROOT/(output+'.npz'),x=x,y=np.asarray(ys,np.float32),base=np.asarray(bases,np.float32),game=np.asarray(game,np.int32))
 with gzip.open(ROOT/(output+'-keys.json.gz'),'wt') as f:json.dump(sorted(keys),f)
 write(ROOT/(output+'.json'),{'paths':accepted,'unique_games':len(accepted),'unique_positions':len(keys),'traces':sorted(traces),'excluded':excluded,'sha256':sha(ROOT/(output+'.npz'))})
 return keys,traces,accepted

def main():
 torch.set_num_threads(1);lock=(ROOT/'campaign.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert (ROOT/'initial-complete.json').exists()
 assert not (ROOT/'campaign-start.json').exists(),'Inspect existing campaign, no automatic rerun'
 plan=read(ROOT/'plan.json');deadline=plan['deadline_utc_epoch'];openings=read(ROOT/'openings.json');write(ROOT/'campaign-start.json',{'at':time.time(),'pid':os.getpid(),'plan_sha256':sha(ROOT/'plan.json')})
 models={s:ROOT/f'models/g0-{s}.pt' for s in SEEDS}
 historical=read(ROOT/'historical.json');traces={g['trace'] for g in historical['games']}
 historicalkeys=set(read(ROOT/'historical-keys.json.gz'))
 finalstarts={q['start_key'] for split in ['final','selection'] for q in openings[split]}
 vp=run_stage(jobs('validation',0,openings['validation']),models,'validation-generation',deadline)
 valkeys,_,_=extract(vp,historicalkeys|finalstarts,set(),'validation')
 assert valkeys,'empty new validation'
 # Retained validation groups/records are frozen and never teachers.
 forbidden=valkeys|historicalkeys|finalstarts
 run_stage(jobs('benchmark',0,openings['selection'],'g10',True),models,'benchmark-0',deadline)
 newpaths=[];history=[]
 for generation in range(1,6):
  event('generation-start',generation=generation,new_unique_teacher_games=(generation-1)*2000)
  paths=run_stage(jobs('train',generation,openings[f'train-g{generation}']),models,f'generation-{generation}',deadline)
  keys,newtraces,accepted=extract(paths,forbidden,traces,f'train-g{generation}',2000)
  traces.update(newtraces);newpaths+=accepted
  # Unified new corpus: exclude duplicates across generations at acceptance.
  extract(newpaths,valkeys|historicalkeys|finalstarts,set(),f'new-through-g{generation}',generation*2000)
  forbidden.update(keys)
  with ProcessPoolExecutor(max_workers=3) as pool:
   futures=[pool.submit(continue_fit,s,generation) for s in SEEDS]
   for f in as_completed(futures):f.result()
  models={s:ROOT/f'models/g{generation}-{s}.pt' for s in SEEDS}
  history.append({'generation':generation,'new_unique_teacher_games':generation*2000,'models':{s:read(ROOT/f'models/g{generation}-{s}.json') for s in SEEDS}})
  write(ROOT/'learning-history.json',history)
  run_stage(jobs('benchmark',generation,openings['selection'],'g10',True),models,f'benchmark-{generation}',deadline)
 # Model selection solely fixed validation MAE; baseline g0 is eligible.
 from blokus.nnue_cpu import SparseNet
 data=np.load(ROOT/'validation.npz');mask=np.ones(len(data['y']),bool);selected={};scores={}
 for seed in SEEDS:
  scores[seed]=[]
  for g in range(6):
   net=SparseNet();net.load_state_dict(torch.load(ROOT/f'models/g{g}-{seed}.pt',map_location='cpu',weights_only=False)['model']);net.eval()
   scores[seed].append(validation(net,data['x'],data['y'],data['base'],mask,1024))
  selected[seed]=min(range(6),key=lambda g:scores[seed][g])
 write(ROOT/'selection.json',{'selected_generations':selected,'validation_mae':scores,'rule':'min validation MAE; ties earlier generation; final not yet evaluated'})
 models={s:ROOT/f'models/g{selected[s]}-{s}.pt' for s in SEEDS}
 run_stage(jobs('final',0,openings['final'],'g10',True),models,'final',deadline)
 run_stage(jobs('standard',0,[{'group':'standard','prefix':[]}],'g10',True),models,'standard',deadline)
 event('computation-complete',new_unique_teacher_games=10000,final_games=768,standard_games=6,audit_complete=False)
if __name__=='__main__':main()
