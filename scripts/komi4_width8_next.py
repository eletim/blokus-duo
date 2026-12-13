"""Seq47: continue width8 g10 to g20 with 33000 genuinely new games."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse,copy,fcntl,gzip,hashlib,json,random,time,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np
import torch
from blokus.engine import State,Move,play,legal_moves,SIZES
from blokus.gen4 import load
from blokus.ppo_policy import collate
from blokus.margin_search import key
from blokus.choice_search import ChoiceSearch as MarginSearch
from blokus.margin_network import MarginNet,NetworkEvaluator,inputs,terminal_margin
from blokus.margin_value import MarginValue
PRIOR=Path('artifacts/komi4-width8');R=Path('artifacts/komi4-width8-next');OLD=Path('artifacts/komi4-scale');TREND=Path('artifacts/komi4-trend');CHOICE=Path('artifacts/komi4-choice');SEEDS=[1751401,1751402,1751403]
R.mkdir(exist_ok=True)
def read(p):
 p=Path(p)
 with (gzip.open(p,'rt') if p.suffix=='.gz' else p.open()) as f:return json.load(f)
def write(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
 if p.suffix=='.gz':
  with gzip.open(tmp,'wt') as f:json.dump(x,f,separators=(',',':'))
 else:tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2))
 tmp.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');torch.save(x,tmp);tmp.replace(p)
def event(stage,**kw):
 x=dict(at=time.time(),stage=stage,komi=4,campaign='width8-next',generation_target=20,additional_generations=10,**kw)
 if 'generation' in kw:x['campaign_generation']=max(0,kw['generation']-10)
 with (R/'operations.jsonl').open('a') as f:f.write(json.dumps(x)+'\n')
 write(R/'status.json',x);print(json.dumps(x),flush=True)
def raw(m):return None if m is None else [m.piece,m.orientation,m.row,m.col]
def state_hash(s):return hashlib.sha256(repr(key(s)).encode()).hexdigest()
def baseline(seed):return str(R/f'models/g10-{seed}.pt')
def model_paths(g):return {str(seed):str(R/f'models/g{g}-{seed}.pt') for seed in SEEDS}
def task(split,i,generation=10,opp=None,seat=0,seed=None):
 seed=seed or SEEDS[i%3]
 train=split=='train';standard=split in ('standard','benchmark-standard') or train and i%10==0
 group=f'{split}-{i:05}' if not train else f'train-g{generation}-{i:05}'
 opponent=opp or ['self','self','past','prior'][i%4]
 return dict(id=f'{split}-g{generation}-{i:05}-{opponent}-{seat}-{seed}',split=split,generation=generation,index=i,group=group,seed=seed,opponent=opponent,seat=seat,
  prefix_seed=1631000000+{'train':1000000,'validation':2000000,'test':3000000,'benchmark':4000000,'selection':5000000,'final':6000000,'standard':7000000,'benchmark-standard':8000000}[split]+(generation*10000 if train else 0)+i,
  prefix_plies=0 if standard else [8,10,12][i%3],opening='standard' if standard else 'uniform-legal' if i%4==0 else 'policy-top16-uniform',
  budget_ms=200 if split in ('train','validation','test') else 500,max_depth=4 if split in ('train','validation','test') else 6,width=8,
  opponent_width=4 if opponent=='gen4' else 8,noise_early=.15 if train else 0,noise_late=.03 if train else 0,noise_early_plies=16,
  noise='uniform sample among search root candidates; search decision also saved' if train else 'none')
def prepare():
 if (R/'plan.json').exists():return
 assert read(PRIOR/'audit.json')['success'], 'Previous completed campaign must pass audit first'
 sources={str(seed):dict(checkpoint=str(PRIOR/f'models/g10-{seed}.pt'),sha256=sha(PRIOR/f'models/g10-{seed}.pt')) for seed in SEEDS}
 for seed,v in sources.items():
  assert sha(v['checkpoint'])==v['sha256']
  p=Path(baseline(seed));p.parent.mkdir(exist_ok=True)
  if p.exists():assert sha(p)==v['sha256']
  else:p.write_bytes(Path(v['checkpoint']).read_bytes())
 tasks=[]
 for g in range(11,21):tasks += [task('train',i,g,seat=i%2) for i in range(3630)]
 for split in ['validation','test']:tasks += [task(split,i,opp=['self','prior','gen4','prior'][i%4],seat=i%2) for i in range(512)]
 for g in range(10,21):
  for split,n in [('benchmark',128),('selection',64),('benchmark-standard',1)]:
   for i in range(n):
    for seed in SEEDS:
     for opp in ['gen4','prior']:
      for seat in [0,1]:tasks.append(task(split,i,g,opp,seat,seed))
 for split,n in [('final',128),('standard',1)]:
  for i in range(n):
   for seed in SEEDS:
    for opp in ['gen4','prior']:
     for seat in [0,1]:tasks.append(task(split,i,10,opp,seat,seed))
 for q in list(tasks):
  if q['split'] in ('final','standard'):
   extra=dict(q);extra['id']=q['id'].replace(q['split']+'-',q['split']+'-baseline-',1);extra['split']=q['split']+'-baseline';tasks.append(extra)
 write(R/'tasks.json',tasks)
 write(R/'plan.json',dict(created_at=time.time(),komi=4,generations=list(range(11,21)),baseline_generation=10,additional_unique_train_target=33000,cumulative_unique_train_target=99000,
  generated_train_slots=36300,train_target_per_generation=3300,spare_slots='330 per generation bounded reserve for duplicates/exclusions, never counted as teachers unless retained; unneeded slots not generated',
  model_seeds=SEEDS,workers=8,max_wall_seconds=86400,max_epochs=50,min_epochs=8,patience=6,batch_size=512,learning_rate=.0003,
  checkpoint_selection='new prediction validation MAE minimum, parent retention allowed; max50/min8/patience6',
  selection='single generation with largest mean point rate over dedicated selection64 groups x3seed x2seats x2opponents; ties earlier generation including g10. Benchmark not used. Never reselect on final.',
  benchmark='same128 starts x3seed x2seats x2opponents=1536/generation10..20; repeated progress benchmark; 12 standard-start diagnostic games separately each generation',
  opening='frozen seed1751401 policy; 25% uniform legal and75% policy-top16-uniform,8/10/12 plies. Training10% standard initial,90% prefixes. Shared standard states excluded from teacher features, not independent samples.',
  final='selected and frozen baseline each on same new fixed128 groups1536 games +12 standard-start diagnostic games (3096 total after selection);  candidate/prior width8,gen4 width4,all500ms depth6',
  training='50% width8 current selfplay,25% older generation(max10,g-2),25% frozen g10. generation200ms depth4. 15% random root choice first16 plies,3% later. Current new data50%loss mass,old66k25%,earlier new25%; first generation old66k50%. Equal per-game base mass.',
  tasks_sha256=sha(R/'tasks.json'),baseline_models={str(seed):sha(baseline(seed)) for seed in SEEDS},source_models=sources,forecast='10-16h initial estimate; hard24h local limit',
  timing='training seconds are epoch training+validation wall, not GPU utilization; generation/evaluation/archive/audit separated',stop='24h/resources/nonfinite/unexpected leakage/insufficient unique data; retain all checkpoints, no success-driven retries'))
 event('plan-frozen',additional_train_target=33000,baseline_train_games=66000,benchmark_games=16896,selection_games=8448,final_games=3096)

_PAIRS={};_VALUES={}
def init_worker():
 torch.set_num_threads(1)
 identity=mp.current_process()._identity;cpu=4+((identity[-1]-1)%8 if identity else 0);os.sched_setaffinity(0,{cpu});os.nice(5)
def pair(seed):
 if seed not in _PAIRS:_PAIRS[seed]=load(seed,'native')
 return _PAIRS[seed]
def net(path):
 if path not in _VALUES:_VALUES[path]=NetworkEvaluator(path)
 return _VALUES[path]
class Gen4Komi:
 def __init__(self,v):self.v=v
 def __call__(self,s):
  if s.done:
   d=terminal_margin(s);return float((d>0)-(d<0))
  return self.v(s)
def prefix(t,policy):
 policy=pair(SEEDS[0])[0]
 s=State();moves=[];rng=random.Random(t['prefix_seed'])
 for _ in range(t['prefix_plies']):
  if t['opening']=='uniform-legal':
   qs=legal_moves(s);m=rng.choice(qs).move if qs else None
  else:
   obs,qs=policy._observation(s)
   if qs:
    with torch.inference_mode():logits,_=policy.model(*collate([obs],'cpu'));order=logits[0].argsort(descending=True).tolist()
    m=qs[rng.choice(order[:16])].move
   else:m=None
  play(s,m,validate=False);moves.append(raw(m))
 return s,moves

def game(job):
 t,modelpath=job;path=R/'games'/(t['id']+'.json.gz');mh=sha(modelpath)
 if path.exists():
  d=read(path);assert d['task']==t and d['model_sha256']==mh;return dict(id=t['id'],seconds=d['seconds'],existing=True)
 policy,v=pair(t['seed']);value=net(modelpath);rv=MarginValue('artifacts/margin-pilot/model.json',4)
 other_path=modelpath if t['opponent']=='self' else str(R/f"models/g{max(10,t['generation']-2)}-{t['seed']}.pt") if t['opponent']=='past' else baseline(t['seed'])
 other=Gen4Komi(v) if t['opponent']=='gen4' else net(other_path)
 agents=[MarginSearch(policy,t['budget_ms'],width,t['max_depth'],value_evaluator=e) for e,width in [(value,t['width']),(other,t['opponent_width'])]]
 s,moves=prefix(t,policy);prefix_moves=copy.deepcopy(moves);start=time.monotonic();stats=[];predictions=[];rngs=[random.Random(t['prefix_seed']+999+p) for p in [0,1]]
 while not s.done:
  p=s.turn;agent=agents[0 if p==t['seat'] else 1]
  # Store prospective root prediction independently of chosen search value.
  if t['split']!='train':predictions.append(dict(ply=len(moves),player=p,adjusted=value(s)))
  m=agent.act(s,rngs[p]);st=copy.deepcopy(agent.stats)
  searched=raw(m);roots=st.get('root_moves') or []
  probability=t['noise_early'] if len(moves)<t['noise_early_plies'] else t['noise_late']
  explored=bool(probability and roots and rngs[p].random()<probability)
  if explored:
   chosen=rngs[p].choice(roots);m=Move(*chosen) if chosen is not None else None
  st.update(search_selected_move=searched,played_move=raw(m),exploration_override=explored)
  stats.append(dict(player=p,agent='candidate' if p==t['seat'] else t['opponent'],**st));play(s,m,validate=True);moves.append(raw(m))
 scores=[s.score(p) for p in [0,1]];remaining=[sum(SIZES[i] for i in range(21) if s.remaining[p]>>i&1) for p in [0,1]]
 d=dict(task=t,model_sha256=mh,opponent_sha256=sha(other_path) if t['opponent']!='gen4' else 'gen4-frozen',moves=moves,prefix=prefix_moves,stats=stats,predictions=predictions,scores=scores,remaining=remaining,adjusted_first_margin=scores[0]-scores[1]-4,trace_sha256=hashlib.sha256(json.dumps(moves).encode()).hexdigest(),seconds=time.monotonic()-start)
 write(path,d);return dict(id=t['id'],seconds=d['seconds'],existing=False)

def run_games(tasks,models,label):
 start=time.monotonic();done=0;seconds=[];existing=0
 with ProcessPoolExecutor(max_workers=8,mp_context=mp.get_context('spawn'),initializer=init_worker) as pool:
  jobs=[pool.submit(game,(t,models[str(t['seed'])])) for t in tasks]
  for f in as_completed(jobs):
   x=f.result();done+=1;seconds.append(x['seconds']);existing+=x['existing']
   if done%32==0 or done==len(tasks):event(label,completed=done,total=len(tasks),generation=tasks[0]['generation'],seconds=time.monotonic()-start,existing=existing)
 result=dict(games=len(tasks),new=len(tasks)-existing,wall_seconds=time.monotonic()-start,worker_game_seconds=sum(seconds),workers=8)

 timing_path=R/(label+'-timing.json')
 if result['new'] or not timing_path.exists():write(timing_path,result)
 return result

def features_one(path):
 d=read(path);s=State();b=[];st=[];ex=[];y=[];keys=[];plies=[];ridge=[];rv=MarginValue('artifacts/margin-pilot/model.json',4)
 for ply,m in enumerate(d['moves']):
  if ply>=len(d['prefix']) and not s.done:
   keys.append(state_hash(s));a,c,e=inputs(s);b.append(a);st.append(c);ex.append(e);plies.append(ply)
   delta=d['adjusted_first_margin'];y.append(delta if s.turn==0 else -delta)
   if d['task']['split']!='train':ridge.append(rv(s))
  play(s,Move(*m) if m is not None else None,validate=False)
 assert s.done and [s.score(p) for p in [0,1]]==d['scores']
 return dict(id=d['task']['id'],group=d['task']['group'],trace=d['trace_sha256'],keys=keys,b=np.array(b,np.uint8),st=np.array(st,np.float32),ex=np.array(ex,np.float32),y=np.array(y,np.float32),ply=np.array(plies,np.int16),ridge=np.array(ridge,np.float32))

def dataset(name,tasks,forbidden=None):
 target=R/'features'/(name+'.npz');meta=target.with_suffix('.json')
 if target.exists():
  saved=read(meta);assert saved['tasks']==[t['id'] for t in tasks]
  return {k:v for k,v in np.load(target).items()},saved
 target.parent.mkdir(exist_ok=True);forbidden=set(forbidden or []);kept=[];excluded=[];traces=set();allkeys=set();group_keys={};raws=[]
 with ProcessPoolExecutor(max_workers=8,mp_context=mp.get_context('spawn'),initializer=init_worker) as pool:
  for x in pool.map(features_one,[str(R/'games'/(t['id']+'.json.gz')) for t in tasks],chunksize=16):
   raws.append(x);group_keys.setdefault(x['group'],set()).update(x['keys'])
 standard_groups={t['group'] for t in tasks if t['split']=='train' and t['opening']=='standard'}
 bad={g for g,ks in group_keys.items() if ks&forbidden and g not in standard_groups}
 oldtraces=set(read(R/'historical-training-traces.json')) if name.startswith('train-') else set()
 if name.startswith('train-'):
  for p in (R/'features').glob('train-g*.json'):oldtraces.update(read(p)['traces'])
 removed_standard_states=0
 for x in raws:
  if x['group'] in bad:excluded.append(dict(id=x['id'],reason='reserved-state-overlap'));continue
  if x['trace'] in traces or x['trace'] in oldtraces:excluded.append(dict(id=x['id'],reason='duplicate-trajectory'));continue
  if x['group'] in standard_groups:
   mask=np.array([k not in forbidden for k in x['keys']]);removed_standard_states+=int((~mask).sum())
   if not mask.any():excluded.append(dict(id=x['id'],reason='all-standard-states-reserved'));continue
   for k in ['b','st','ex','y','ply']:x[k]=x[k][mask]
   x['keys']=[k for k,ok in zip(x['keys'],mask) if ok]
  traces.add(x['trace']);allkeys.update(x['keys']);kept.append(x)
 if not kept:raise RuntimeError('empty dataset '+name)
 if name.startswith('train-') and len(kept)!=3300:raise RuntimeError(f'Expected3300 new unique games, got{len(kept)}; preserve generated data for review')
 arrays={k:np.concatenate([x[k] for x in kept]) for k in ['b','st','ex','y','ply','ridge']}
 arrays['w']=np.concatenate([np.full(len(x['y']),1/len(x['y']),np.float32) for x in kept]);arrays['game']=np.concatenate([np.full(len(x['y']),i,np.int32) for i,x in enumerate(kept)])
 arrays['group']=np.concatenate([np.full(len(x['y']),x['group']) for x in kept])
 tmp=target.with_suffix('.tmp.npz');np.savez_compressed(tmp,**arrays);tmp.replace(target)
 metadata=dict(removed_shared_standard_states=removed_standard_states,unique_positions=len(allkeys),name=name,tasks=[t['id'] for t in tasks],unique_games=len(kept),positions=len(arrays['y']),groups=len({x['group'] for x in kept}),excluded=excluded,keys=sorted(allkeys),traces=sorted(traces),game_ids=[x['id'] for x in kept],sha256=sha(target))
 write(meta,metadata);event('features-ready',dataset=name,unique_games=len(kept),positions=len(arrays['y']),excluded=len(excluded));return arrays,metadata

def old_keys():
 keys=set(read(OLD/'old-state-hashes.json.gz'))
 for p in (OLD/'features').glob('*.json'):keys.update(read(p)['keys'])
 return keys

def reserve_prefixes():
 path=R/'reserved-prefix-keys.json'
 if path.exists():return set(read(path))
 keys=set();identities={}
 for t in read(R/'tasks.json'):
  if t['split'] not in ('benchmark','selection','final','standard','benchmark-standard'):continue
  k=(t['split'],t['index'])
  if str(k) in identities:continue
  s,m=prefix(t,pair(SEEDS[0])[0]);h=state_hash(s);keys.add(h);identities[str(k)]=dict(hash=h,moves=m)
 write(path,sorted(keys));write(R/'frozen-prefixes.json',identities);return keys

def metrics(y,p,w):
 e=p-y;return dict(mae=float(np.average(abs(e),weights=w)),bias=float(np.average(e,weights=w)),rmse=float(np.sqrt(np.average(e*e,weights=w))))
def predict(model,data,device):
 model.eval();out=[]
 with torch.inference_mode():
  for i in range(0,len(data['y']),1024):out.append(model(*[torch.as_tensor(data[k][i:i+1024],device=device) for k in ['b','st','ex']]).cpu().numpy())
 return np.concatenate(out)
def details(data,p):
 r=metrics(data['y'],p,data['w']);r['stages']={name:metrics(data['y'][j],p[j],data['w'][j]) for name,j in [('early',data['ply']<16),('middle',(data['ply']>=16)&(data['ply']<30)),('late',data['ply']>=30)] if np.any(j)};return r

def cap():
 if time.time()-read(R/'plan.json')['created_at']>86400:raise RuntimeError('24-hour operational limit reached; checkpoints retained')
 if Path('/proc/meminfo').exists():
  kb=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))
  if kb<4*1024*1024:raise RuntimeError('less than 4GiB available RAM; preserve production services')

def train(g,seed,tr,va,base):
 path=R/f'models/g{g}-{seed}.pt';last=R/f'models/g{g}-{seed}-last.pt';result=R/f'training/g{g}-{seed}.json'
 if result.exists():
  r=read(result);assert sha(path)==r['sha256'];return r
 torch.manual_seed(seed+g*100);np.random.seed(seed+g*100);device='cuda';torch.cuda.set_per_process_memory_fraction(.65)
 model=MarginNet().to(device);model.load_state_dict(torch.load(base,map_location=device,weights_only=False)['model'])
 opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.001);scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=2,factor=.5,min_lr=1e-5)
 rng=np.random.default_rng(seed+g*100);history=[];epoch0=0;updates=0;seconds=0.;best=float('inf');best_epoch=-1;stale=0
 if last.exists():
  ck=torch.load(last,map_location=device,weights_only=False);model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);scheduler.load_state_dict(ck['scheduler']);rng.bit_generator.state=ck['numpy_rng'];torch.set_rng_state(ck['torch_rng'].cpu());torch.cuda.set_rng_state(ck['cuda_rng'].cpu());history=ck['history'];epoch0=ck['epoch']+1;updates=ck['updates'];seconds=ck['seconds'];best=ck['best'];best_epoch=ck['best_epoch'];stale=ck['stale']
 else:
  initial=details(va,predict(model,va,device));best=initial['mae'];history=[dict(epoch=-1,validation=initial,seconds=0,updates=0)]
  save(path,dict(model={k:v.detach().cpu() for k,v in model.state_dict().items()},komi=4,seed=seed,generation=g,epoch=-1,parent_sha256=sha(base)))
 # Load feature arrays once, not from compressed NPZ for every minibatch.
 n=len(tr['y']);weights=tr['w']*n/sum(tr['w'])
 for ep in range(epoch0,50):
  cap();start=time.monotonic();model.train();order=rng.permutation(n);loss_sum=0.;nb=0
  for i in range(0,n,512):
   j=order[i:i+512];args=[torch.as_tensor(tr[k][j],device=device) for k in ['b','st','ex']];y=torch.as_tensor(tr['y'][j],device=device);w=torch.as_tensor(weights[j],device=device)
   opt.zero_grad();p=model(*args);loss=(torch.nn.functional.smooth_l1_loss(p/32,y/32,reduction='none')*w).mean()
   if not torch.isfinite(loss):raise RuntimeError('nonfinite training loss')
   loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();updates+=1;nb+=1;loss_sum+=loss.item()
  val=details(va,predict(model,va,device));scheduler.step(val['mae']);seconds+=time.monotonic()-start
  improved=val['mae']<best-1e-4
  if improved:best=val['mae'];best_epoch=ep;stale=0;save(path,dict(model={k:v.detach().cpu() for k,v in model.state_dict().items()},komi=4,seed=seed,generation=g,epoch=ep,parent_sha256=sha(base)))
  else:stale+=1
  history.append(dict(epoch=ep,train_loss=loss_sum/nb,validation=val,seconds=seconds,updates=updates,lr=opt.param_groups[0]['lr']))
  save(last,dict(model={k:v.detach().cpu() for k,v in model.state_dict().items()},komi=4,seed=seed,generation=g,epoch=ep,optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),numpy_rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),history=history,updates=updates,seconds=seconds,best=best,best_epoch=best_epoch,stale=stale))
  event('training',generation=g,seed=seed,epoch=ep+1,updates=updates,training_seconds=seconds,positions=n,validation=val,best_mae=best,selected_epoch=best_epoch)
  if ep+1>=8 and stale>=6:break
 r=dict(generation=g,seed=seed,epochs=len(history)-1,updates=updates,seconds=seconds,history=history,selected_epoch=best_epoch,validation_mae=best,sha256=sha(path),checkpoint=str(path),train_positions=n,selection='validation only; retained parent allowed')
 write(result,r);return r

def pack_training(current,previous,legacy):
 old={k:np.concatenate([x[k] for x in legacy]) for k in ['b','st','ex','y','w']}
 groups=[old]+previous+[current];masses=[.25 if previous else .5]+([.25/len(previous)]*len(previous) if previous else [])+[.5]
 arrays={k:np.concatenate([x[k] for x in groups]) for k in ['b','st','ex','y']}
 arrays['w']=np.concatenate([x['w']/sum(x['w'])*mass for x,mass in zip(groups,masses)])
 return arrays

def snapshot(g,unique,positions):
 training=[read(p) for p in sorted((R/'training').glob('*.json'))]
 write(R/'learning-progress.json',dict(generation=g,additional_unique_train_games=unique,cumulative_unique_train_games=66000+unique,new_training_positions=positions,training=training))

def historical():
 path=R/'historical-evaluation-keys.json.gz'
 if path.exists():return set(read(path))
 known=set(read(PRIOR/'historical-evaluation-keys.json.gz'))
 for p in (PRIOR/'games').glob('*.json.gz'):
  d=read(p)
  if d['task']['split']=='train':continue
  state=State()
  for ply,m in enumerate(d['moves']):
   if ply>=len(d['prefix']):known.add(state_hash(state))
   play(state,Move(*m) if m is not None else None,validate=False)
 write(path,sorted(known));return known

def summarize_generation(g):
 from scripts.summarize_komi4_scale import row,summarize
 from scripts.trend_paired_intervals import paired
 path=R/f'benchmark-{g}-summary.json'
 if path.exists():return
 ds=[read(p) for p in sorted((R/'games').glob(f'benchmark-g{g}-*.json.gz'))];assert len(ds)==1536
 rr=[row(x) for x in ds];bb=[row(read(p)) for p in sorted((R/'games').glob('benchmark-g10-*.json.gz'))];out={}
 for opp in ['gen4','prior']:
  rows=[x for x in rr if x['opponent']==opp]
  out[opp]=dict(overall=summarize(rows),seats={str(s):summarize([x for x in rows if x['seat']==s]) for s in [0,1]},seeds={str(s):summarize([x for x in rows if x['seed']==s]) for s in SEEDS},versus_g0=paired([x for x in bb if x['opponent']==opp],rows))
 standard=[row(read(p)) for p in (R/'games').glob(f'benchmark-standard-g{g}-*.json.gz')]
 write(path,dict(generation=g,cumulative_unique_train_games=66000+(g-10)*3300,opponents=out,standard={o:summarize([x for x in standard if x['opponent']==o]) for o in ['gen4','prior']},meaning='Repeated benchmark, not model selection or unknown final. Standard-start games are separate known-condition diagnostics.'))

def selection_score(g):
 ds=[read(p) for p in (R/'games').glob(f'selection-g{g}-*.json.gz')];assert len(ds)==768
 values=[d['adjusted_first_margin']*(1 if d['task']['seat']==0 else -1) for d in ds]
 return sum(1 if x>0 else .5 if x==0 else 0 for x in values)/len(values)

def reserve_evaluations(g,reserved,trainkeys):
 for split in ['benchmark','selection']:
  for p in (R/'games').glob(f'{split}-g{g}-*.json.gz'):
   ks=set(features_one(p)['keys'])
   if ks&trainkeys:raise RuntimeError(f'{split} intersects teacher states; stop and audit')
   reserved.update(ks)

def train_tasks(g,tasks,models,reserved,previous_traces):
 pool=[q for q in tasks if q['split']=='train' and q['generation']==g]
 # Finite reserve slots are used only when full trajectories repeat or touch reserved states.
 accepted=[];seen=set(previous_traces);rejected=[];cursor=0
 while len(accepted)<3300 and cursor<len(pool):
  cap();batch=pool[cursor:cursor+min(3300-len(accepted),len(pool)-cursor)];cursor+=len(batch)
  run_games(batch,models,f'generation-{g}-batch-{cursor}')
  for q in batch:
   x=features_one(R/'games'/(q['id']+'.json.gz'));ks=set(x['keys'])
   reason='duplicate-trajectory' if x['trace'] in seen else 'reserved-state-overlap' if ks&reserved and q['opening']!='standard' else 'all-standard-states-reserved' if not ks-reserved else None
   if reason:rejected.append(dict(id=q['id'],reason=reason));continue
   seen.add(x['trace']);accepted.append(q)
 write(R/f'train-g{g}-acceptance.json',dict(generated_slots=cursor,accepted=[q['id'] for q in accepted],rejected=rejected))
 if len(accepted)!=3300:raise RuntimeError('bounded reserve exhausted; partial unique count='+str(len(accepted)))
 return accepted

def run_campaign():
 tasks=read(R/'tasks.json');plan=read(R/'plan.json');assert sha(R/'tasks.json')==plan['tasks_sha256']
 for seed in SEEDS:assert sha(baseline(seed))==plan['baseline_models'][str(seed)]
 cap();base=model_paths(10)
 legacy_paths=sorted((OLD/'features').glob('train-g*.npz'))+sorted((TREND/'features').glob('train-g*.npz'))+sorted((PRIOR/'features').glob('train-g*.npz'))
 metas=[read(p.with_suffix('.json')) for p in legacy_paths];legacy_traces=set().union(*(set(x['traces']) for x in metas));assert len(legacy_traces)==66000
 trainkeys=set().union(*(set(x['keys']) for x in metas));reserved=historical()|reserve_prefixes()
 write(R/'historical-training-traces.json',sorted(legacy_traces))
 write(R/'source-data.json',dict(unique_games=66000,positions=sum(x['positions'] for x in metas),sources=[dict(path=str(p),sha256=sha(p)) for p in legacy_paths]))
 run_games([q for q in tasks if q['split'] in ('validation','test')],base,'reserved-data')
 va,vm=dataset('validation',[q for q in tasks if q['split']=='validation'],reserved|trainkeys)
 te,tm=dataset('test',[q for q in tasks if q['split']=='test'],reserved|trainkeys|set(vm['keys']))
 reserved|=set(vm['keys'])|set(tm['keys'])
 if not (R/'baseline-validation.json').exists():write(R/'baseline-validation.json',{str(seed):details(va,predict(NetworkEvaluator(baseline(seed)).model,va,'cpu')) for seed in SEEDS})
 previous=[];legacy=[dict(np.load(p)) for p in legacy_paths];alltraces=set(legacy_traces);newkeys=set();unique=positions=0
 for g in range(10,21):
  cap()
  if g>10:
   models=model_paths(g-1);ts=train_tasks(g,tasks,models,reserved,alltraces)
   tr,meta=dataset(f'train-g{g}',ts,reserved)
   assert not set(meta['traces'])&alltraces
   alltraces.update(meta['traces']);newkeys.update(meta['keys']);trainkeys.update(meta['keys']);unique+=meta['unique_games'];positions+=meta['positions']
   merged=pack_training(tr,previous,legacy)
   for seed in SEEDS:train(g,seed,merged,va,models[str(seed)])
   del merged
   previous.append(tr);snapshot(g,unique,positions)
   write(R/'unique-progress.json',dict(additional_unique_games=unique,cumulative_unique_games=66000+unique,new_positions=positions,new_unique_positions=len(newkeys),all_unique_positions=len(trainkeys)))
   event('generation-trained',generation=g,additional_unique_train_games=unique,cumulative_unique_train_games=66000+unique,new_unique_positions=len(newkeys))
  run_games([q for q in tasks if q['split']=='benchmark' and q['generation']==g],model_paths(g),f'benchmark-{g}')
  run_games([q for q in tasks if q['split']=='benchmark-standard' and q['generation']==g],model_paths(g),f'standard-{g}')
  run_games([q for q in tasks if q['split']=='selection' and q['generation']==g],model_paths(g),f'selection-{g}')
  reserve_evaluations(g,reserved,trainkeys);summarize_generation(g)
  write(R/f'selection-{g}-score.json',dict(generation=g,point_rate=selection_score(g),games=768,groups=64))
 assert unique==33000
 scores=[read(R/f'selection-{g}-score.json') for g in range(10,21)];chosen=max(scores,key=lambda v:(v['point_rate'],-v['generation']))['generation']
 selection=dict(generation=chosen,models={s:dict(checkpoint=p,sha256=sha(p)) for s,p in model_paths(chosen).items()},scores=scores,criterion=plan['selection'])
 if (R/'selection.json').exists():assert read(R/'selection.json')==selection
 else:write(R/'selection.json',selection)
 if not (R/'prediction-test.json').exists():
  result={str(s):details(te,predict(NetworkEvaluator(model_paths(chosen)[str(s)]).model,te,'cpu')) for s in SEEDS}
  for s in SEEDS:result[f'baseline-{s}']=details(te,predict(NetworkEvaluator(baseline(s)).model,te,'cpu'))
  write(R/'prediction-test.json',dict(models=result,groups=tm['groups'],positions=tm['positions']))
 run_games([q for q in tasks if q['split'] in ('final-baseline','standard-baseline')],model_paths(10),'final-baseline-evaluation')
 run_games([q for q in tasks if q['split'] in ('final','standard')],model_paths(chosen),'final-evaluation')
 event('computation-complete',additional_unique_train_games=unique,cumulative_unique_train_games=99000,generations=10)

if __name__=='__main__':
 torch.set_num_threads(1);parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','run']);a=parser.parse_args()
 lock=(R/'.run.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 try:
  {'prepare':prepare,'run':run_campaign}[a.stage]()
 except Exception as error:
  event('failed',error=repr(error));raise
