"""Bounded move-choice experiment. Reuses saved training; no historical replay jobs."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import copy,fcntl,json,time,random,hashlib,argparse
from pathlib import Path
import numpy as np
import torch
from scripts import komi4_trend as t
from blokus.choice_network import ChoiceNet,ChoiceEvaluator
from blokus.choice_search import ChoiceSearch
from blokus.margin_network import NetworkEvaluator,terminal_margin
from blokus.engine import State,Move,play,SIZES
R=Path('artifacts/komi4-choice');R.mkdir(exist_ok=True)
TREND=Path('artifacts/komi4-trend');SCALE=Path('artifacts/komi4-scale');SEEDS=t.SEEDS
read,write,sha,save=t.read,t.write,t.sha,t.save
t.R=R
BASE=read(TREND/'selection.json')['models']
def baseline(seed):return BASE[str(seed)]['checkpoint']
t.baseline=baseline
CACHE={}
def evaluator(path):
 if path not in CACHE:CACHE[path]=ChoiceEvaluator(path) if 'komi4-choice/models' in path else NetworkEvaluator(path)
 return CACHE[path]
def modelpaths(config):
 if config.startswith('margin'):return {str(s):baseline(s) for s in SEEDS}
 a=config.split('-')[0];return {str(s):str(R/f'models/{a}-{s}.pt') for s in SEEDS}
def configs():return [f'{m}-w{w}' for m in ['margin','dual025','dual100'] for w in [4,8,16]]
def task(split,i,config='margin-w4',opp='gen4',seat=0,seed=1751401):
 d=t.task('final' if split in ['validation-match','final'] else 'standard' if split=='standard' else split,i,opp=opp,seat=seat,seed=seed)
 d.update(id=f'{split}-{config}-{i:05}-{opp}-{seat}-{seed}',split=split,config=config,group=f'{split}-{i:05}',generation=0,width=int(config.split('-w')[1]),prefix_seed=931000000+{'validation':1000000,'test':2000000,'validation-match':3000000,'final':4000000,'standard':5000000}[split]+i)
 return d

def prepare():
 if (R/'plan.json').exists():return
 tasks=[]
 for split in ['validation','test']:
  for i in range(512):tasks.append(task(split,i,opp=['gen4','prior'][i%2],seat=i%2,seed=SEEDS[i%3]))
 for split,n in [('validation-match',64),('final',128),('standard',1)]:
  for c in configs():
   for i in range(n):
    for seed in SEEDS:
     for opp in ['gen4','prior']:
      for seat in [0,1]:tasks.append(task(split,i,c,opp,seat,seed))
 write(R/'tasks.json',tasks)
 write(R/'plan.json',dict(created_at=time.time(),komi=4,tasks_sha256=sha(R/'tasks.json'),source_models=BASE,train_games=33000,seeds=SEEDS,loss_weights=[.25,1.],max_epochs=50,min_epochs=10,patience=8,max_wall_seconds=86400,workers=8,
  checkpoint_selection='minimum validation CE*alpha + smoothL1(margin/32), patience8/min10/max50; all games equal mass',
  configuration_selection='choose alpha with highest mean validation-match point rate across all3 widths,seeds,seats,opponents; ties alpha .25. No final outcomes used. Report all6 margin/selecteddual width configurations.',
  validation_matches=6912,final_matches=9216,standard_matches=72,search='500ms max depth6; width is top-k frozen policy candidates at root AND internal nodes; greedy fallback retained. Opponent always width4. Diagnostic 2000ms separate.',
  final='new reserved128groups, same prefixes across configs/seeds/seats; old tests known and excluded; final data never teachers',
  forecast='5-9h initial, local 24h ceiling, no indefinite loop',diagnostic='64 saved validation-match positions; same state all configs at500ms; selecteddual width16 at2000ms separately, record root candidates and omissions'))
 t.event('plan-frozen')

def game(job):
 q,path=job;out=R/'games'/(q['id']+'.json.gz');mh=sha(path)
 if out.exists():
  d=read(out);assert d['task']==q and d['model_sha256']==mh;return dict(id=q['id'],seconds=d['seconds'],existing=True)
 policy,v=t.pair(q['seed']);ev=evaluator(path);other=t.Gen4Komi(v) if q['opponent']=='gen4' else evaluator(baseline(q['seed']))
 agents=[ChoiceSearch(policy,q['budget_ms'],q['width'],q['max_depth'],value_evaluator=ev),ChoiceSearch(policy,q['budget_ms'],4,q['max_depth'],value_evaluator=other)]
 s,moves=t.prefix(q,policy);pre=copy.deepcopy(moves);stats=[];preds=[];rngs=[random.Random(q['prefix_seed']+999+p) for p in [0,1]];start=time.monotonic()
 while not s.done:
  p=s.turn;a=agents[0 if p==q['seat'] else 1]
  if isinstance(ev,ChoiceEvaluator):margin,wdl=ev.predictions(s);preds.append(dict(ply=len(moves),player=p,margin=margin,wdl=wdl,meaning='uncalibrated mover loss/draw/win; komi4'))
  else:preds.append(dict(ply=len(moves),player=p,margin=ev(s)))
  m=a.act(s,rngs[p]);stats.append(dict(player=p,agent='candidate' if p==q['seat'] else q['opponent'],**copy.deepcopy(a.stats)));play(s,m,validate=True);moves.append(t.raw(m))
 scores=[s.score(p) for p in [0,1]]
 write(out,dict(task=q,model_sha256=mh,moves=moves,prefix=pre,stats=stats,predictions=preds,scores=scores,remaining=[sum(SIZES[i] for i in range(21) if s.remaining[p]>>i&1) for p in [0,1]],adjusted_first_margin=scores[0]-scores[1]-4,trace_sha256=hashlib.sha256(json.dumps(moves).encode()).hexdigest(),seconds=time.monotonic()-start))
 return dict(id=q['id'],seconds=time.monotonic()-start,existing=False)
t.game=game

def validate(model,data,alpha):
 model.eval();ps=[];ls=[]
 with torch.inference_mode():
  for i in range(0,len(data['y']),1024):
   m,l=model.both(*[torch.as_tensor(data[k][i:i+1024],device='cuda') for k in ['b','st','ex']]);ps.append(m.cpu());ls.append(l.cpu())
 p=torch.cat(ps);l=torch.cat(ls);y=torch.as_tensor(data['y']);w=torch.as_tensor(data['w']);labels=torch.sign(y).long()+1
 ce=torch.nn.functional.cross_entropy(l,labels,reduction='none');ml=torch.nn.functional.smooth_l1_loss(p/32,y/32,reduction='none');probs=l.softmax(-1)
 return dict(objective=float(((alpha*ce+ml)*w).sum()/w.sum()),ce=float((ce*w).sum()/w.sum()),mae=float(((p-y).abs()*w).sum()/w.sum()),bias=float(((p-y)*w).sum()/w.sum()),brier=float((((probs-torch.nn.functional.one_hot(labels,3))**2).sum(1)*w).sum()/w.sum()))

def train(seed,alpha,tr,va):
 name='dual025' if alpha==.25 else 'dual100';path=R/f'models/{name}-{seed}.pt';last=R/f'models/{name}-{seed}-last.pt';report=R/f'training/{name}-{seed}.json'
 if report.exists():assert read(report)['sha256']==sha(path);return
 torch.manual_seed(seed);rng=np.random.default_rng(seed);model=ChoiceNet().cuda();model.load_state_dict(torch.load(baseline(seed),map_location='cuda',weights_only=False)['model'],strict=False)
 opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.001);scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=3,factor=.5);history=[];best=float('inf');stale=0;updates=0;seconds=0;start_ep=0
 if last.exists():
  ck=torch.load(last,map_location='cuda',weights_only=False);model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);scheduler.load_state_dict(ck['scheduler']);rng.bit_generator.state=ck['rng'];torch.set_rng_state(ck['torch_rng'].cpu());torch.cuda.set_rng_state(ck['cuda_rng'].cpu());history=ck['history'];best=ck['best'];stale=ck['stale'];updates=ck['updates'];seconds=ck['seconds'];start_ep=ck['epoch']+1
 n=len(tr['y']);weights=tr['w']*n/sum(tr['w'])
 for ep in range(start_ep,50):
  t.cap();start=time.monotonic();model.train();order=rng.permutation(n)
  for i in range(0,n,512):
   j=order[i:i+512];m,l=model.both(*[torch.as_tensor(tr[k][j],device='cuda') for k in ['b','st','ex']]);y=torch.as_tensor(tr['y'][j],device='cuda');w=torch.as_tensor(weights[j],device='cuda');labels=torch.sign(y).long()+1
   loss=((torch.nn.functional.smooth_l1_loss(m/32,y/32,reduction='none')+alpha*torch.nn.functional.cross_entropy(l,labels,reduction='none'))*w).mean();assert torch.isfinite(loss);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();updates+=1
  val=validate(model,va,alpha);scheduler.step(val['objective']);seconds+=time.monotonic()-start
  history.append(dict(epoch=ep,validation=val,seconds=seconds,updates=updates))
  state={k:v.detach().cpu() for k,v in model.state_dict().items()}
  if val['objective']<best-1e-5:
   best=val['objective'];stale=0;save(path,dict(model=state,komi=4,seed=seed,epoch=ep,alpha=alpha,validation=val))
  else:stale+=1
  save(last,dict(model=state,komi=4,epoch=ep,optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),history=history,best=best,stale=stale,updates=updates,seconds=seconds))
  t.event('training',model=name,seed=seed,epoch=ep+1,updates=updates,seconds=seconds,validation=val)
  if ep+1>=10 and stale>=8:break
 write(report,dict(seed=seed,alpha=alpha,epochs=len(history),updates=updates,seconds=seconds,positions=n,unique_games=33000,sha256=sha(path),history=history));del model;torch.cuda.empty_cache()

def diagnostic(tasks,chosen):
 if (R/'diagnostic.json').exists():return
 rows=[]
 for i in range(64):
  q=next(q for q in tasks if q['split']=='validation-match' and q['index']==i and q['config']=='margin-w4' and q['seed']==SEEDS[0] and q['seat']==0 and q['opponent']=='gen4')
  d=read(R/'games'/(q['id']+'.json.gz'));s=State()
  for m in d['prefix']:play(s,Move(*m) if m else None,validate=False)
  p,_=t.pair(q['seed']);runs={}
  for c in ['margin-w4','margin-w8','margin-w16']+[chosen+f'-w{w}' for w in [4,8,16]]+[chosen+'-w16-2000ms']:
   budget=2000 if c.endswith('2000ms') else 500;cfg=c.replace('-2000ms','');a=ChoiceSearch(p,budget,int(cfg.split('-w')[1]),6,value_evaluator=evaluator(modelpaths(cfg)[str(q['seed'])]));m=a.act(s,random.Random(q['prefix_seed']+999));runs[c]=dict(move=t.raw(m),stats=a.stats)
  rows.append(dict(group=q['group'],prefix=d['prefix'],runs=runs));t.event('diagnostic',completed=i+1,total=64)
 write(R/'diagnostic.json',dict(rows=rows,meaning='same saved validation starts; longer-time width16 choice is diagnostic, not ground truth or main500ms comparison'))

def run():
 torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.65);tasks=read(R/'tasks.json');assert sha(R/'tasks.json')==read(R/'plan.json')['tasks_sha256']
 for s,v in BASE.items():assert sha(v['checkpoint'])==v['sha256']
 oldfiles=list((SCALE/'features').glob('train-g*.npz'))+list((TREND/'features').glob('train-g*.npz'));oldmeta=[read(p.with_suffix('.json')) for p in oldfiles];assert sum(x['unique_games'] for x in oldmeta)==33000
 forbidden=set().union(*(set(x['keys']) for x in oldmeta))
 # Previously observed test/validation and benchmark states remain known, never newly held-out.
 for root in [SCALE,TREND]:
  for p in (root/'features').glob('*.json'):forbidden.update(read(p)['keys'])
 if not (R/'reserved-prefixes.json').exists():
  seen={}
  for q in tasks:
   ident=(q['split'],q['index'])
   if ident not in seen:
    s,m=t.prefix(q,None);seen[ident]=dict(moves=m,key=t.state_hash(s))
  assert not {v['key'] for k,v in seen.items() if k[0]!='standard'}&forbidden
  write(R/'reserved-prefixes.json',{str(k):v for k,v in seen.items()})
 # Exclude complete historical evaluation trajectories as known evidence.
 known_path=R/'historical-evaluation-keys.json.gz'
 if known_path.exists():forbidden.update(read(known_path))
 else:
  known=set()
  for root in [SCALE,TREND]:
   for p in (root/'games').glob('*.json.gz'):
    d=read(p)
    if d['task']['split']=='train':continue
    state=State()
    for ply,m in enumerate(d['moves']):
     if ply>=len(d['prefix']):known.add(t.state_hash(state))
     play(state,Move(*m) if m is not None else None,validate=False)
  write(known_path,sorted(known));forbidden.update(known)
 reserved={v['key'] for k,v in read(R/'reserved-prefixes.json').items() if 'validation-match' in k or 'final' in k or 'standard' in k}
 t.run_games([q for q in tasks if q['split'] in ['validation','test']],modelpaths('margin-w4'),'reserved-data')
 va,vm=t.dataset('validation',[q for q in tasks if q['split']=='validation'],forbidden|reserved)
 te,tm=t.dataset('test',[q for q in tasks if q['split']=='test'],forbidden|reserved|set(vm['keys']))
 arrays=[dict(np.load(p)) for p in oldfiles];tr={k:np.concatenate([a[k] for a in arrays]) for k in ['b','st','ex','y','w']};del arrays
 write(R/'source-data.json',dict(unique_games=33000,positions=len(tr['y']),sources=[dict(path=str(p),sha256=sha(p)) for p in oldfiles],meaning='existing games reused, no newly generated train games'))
 for alpha in [.25,1.]:
  for seed in SEEDS:train(seed,alpha,tr,va)
 del tr
 for c in configs():t.cap();t.run_games([q for q in tasks if q['split']=='validation-match' and q['config']==c],modelpaths(c),'validation-'+c)
 if not (R/'selection.json').exists():
  scores={}
  for c in configs():
   vals=[]
   for q in tasks:
    if q['split']!='validation-match' or q['config']!=c:continue
    d=read(R/'games'/(q['id']+'.json.gz'));m=d['adjusted_first_margin']*(1 if q['seat']==0 else -1);vals.append(1 if m>0 else .5 if m==0 else 0)
   scores[c]=sum(vals)/len(vals)
  chosen=max(['dual025','dual100'],key=lambda c:(sum(scores[c+f'-w{w}'] for w in [4,8,16]),c=='dual025'))
  write(R/'selection.json',dict(at=time.time(),scores=scores,chosen=chosen,rule=read(R/'plan.json')['configuration_selection']))
 chosen=read(R/'selection.json')['chosen'];finalconfigs=[f'{m}-w{w}' for m in ['margin',chosen] for w in [4,8,16]]
 if not (R/'prediction-test.json').exists():
  write(R/'prediction-test.json',{str(s):validate(evaluator(modelpaths(chosen+'-w4')[str(s)]).model.cuda(),te,.25 if chosen=='dual025' else 1.) for s in SEEDS});CACHE.clear()
 for c in finalconfigs:t.cap();t.run_games([q for q in tasks if q['split'] in ['final','standard'] and q['config']==c],modelpaths(c),'final-'+c)
 diagnostic(tasks,chosen);t.event('computation-complete',unique_training_games=33000,final_configs=finalconfigs)

if __name__=='__main__':
 torch.set_num_threads(1);p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','run']);a=p.parse_args();lock=(R/'.run.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 try: {'prepare':prepare,'run':run}[a.stage]()
 except Exception as e:t.event('failed',error=repr(e));raise
