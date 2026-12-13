"""Bounded CPU-only spectator matches. Never trains or enters evaluation datasets."""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['CUDA_VISIBLE_DEVICES']=''
import hashlib,json,time,random,sys,resource,ctypes,io
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'artifacts/viewer-live';R.mkdir(exist_ok=True)
def write(path,data):
 path=Path(path);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False));tmp.replace(path)
def read(path):return json.loads(Path(path).read_text())
def limits():
 os.nice(15);os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});resource.setrlimit(resource.RLIMIT_AS,(8*1024**3,8*1024**3));resource.setrlimit(resource.RLIMIT_CPU,(3600,3600));ctypes.CDLL(None).prctl(1,15)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def registry():
 import torch
 from .margin_network import NetworkEvaluator
 from .gen4 import verify,ROOT as GROOT
 torch.set_num_threads(1);items=[];cache=R/'models';cache.mkdir(exist_ok=True)
 for report in sorted(p for folder in ['komi4-width8','komi4-width8-next'] for p in (ROOT/'artifacts'/folder/'training').glob('g*-1751401.json')):
  try:
   row=read(report);src=ROOT/row['checkpoint'];digest=row['sha256'];target=cache/(digest+'.pt')
   if not target.exists():
    data=src.read_bytes()
    if hashlib.sha256(data).hexdigest()!=digest:continue
    ck=torch.load(io.BytesIO(data),map_location='cpu',weights_only=False)
    if ck.get('komi')!=4 or not all(torch.isfinite(v).all() for v in ck['model'].values()):continue
    tmp=target.with_suffix('.tmp');tmp.write_bytes(data);NetworkEvaluator(tmp);tmp.replace(target)
   if sha(target)!=digest:continue
   items.append(dict(id='g'+str(row['generation']),generation=row['generation'],name=f"点差AI 第{row['generation']}世代",sha256=digest,path=str(target),width=8,unit='points',seed=1751401))
  except (OSError,ValueError,KeyError,RuntimeError):continue
 # g0 has its own frozen manifest rather than a training-completion report.
 plan=read(ROOT/'artifacts/komi4-width8/plan.json');digest=plan['baseline_models']['1751401'];src=ROOT/'artifacts/komi4-width8/models/g0-1751401.pt';target=cache/(digest+'.pt')
 if sha(src)==digest:
  if not target.exists():
   v=NetworkEvaluator(src);assert all(torch.isfinite(t).all() for t in v.model.state_dict().values());target.write_bytes(src.read_bytes())
  assert sha(target)==digest
  items.append(dict(id='g0',generation=0,name='凍結基準 点差AI 第0世代',sha256=digest,path=str(target),width=8,unit='points',seed=1751401))
 manifest=verify();row=next(x for x in manifest['models'] if x['seed']==1751401)
 for item in items:item['policy_sha256']=row['policy']['sha256']
 items.sort(key=lambda x:x['generation']);latest=items[-1]['id'] if items else None
 items.append(dict(id='gen4',generation=-1,name='gen4凍結（符号評価）',sha256=row['value']['sha256'],policy_sha256=row['policy']['sha256'],width=4,unit='uncalibrated-score',seed=1751401))
 from .g10_frozen import verify as verify_main,info as main_info
 verify_main();items.append(main_info())
 result=dict(at=time.time(),models=items,latest=latest,main='g10-frozen',definition='メインは選択済g10 frozen・seed1751401固定。最新学習g20とは別。新世代でメインは自動変更しない。');write(R/'registry.json',result);return result

def run():
 import torch
 from .engine import State,play,cells_of
 from .gen4 import load
 from .choice_search import ChoiceSearch
 from .margin_network import NetworkEvaluator,terminal_margin
 torch.set_num_threads(1);_,genvalue=load(1751401,'native')
 from .g10_frozen import load as load_main
 policy,_=load_main();number=0
 class GenValue:
  def __call__(self,s):
   if s.done:
    v=terminal_margin(s);return float((v>0)-(v<0))
   return genvalue(s)
 def active():
  try:return read(R/'lease.json')['expires']>time.time()
  except (OSError,ValueError,KeyError):return False
 def pause(seconds):
  until=time.monotonic()+seconds
  while time.monotonic()<until:
   if not active():return False
   time.sleep(.1)
  return active()
 while active():
  reg=registry();models={m['id']:m for m in reg['models']};cmd=read(R/'command.json');latest=models[reg['main']];opponent=models[cmd['opponent']];seat=number%2;both=[latest,opponent] if seat==0 else [opponent,latest]
  evaluators=[GenValue() if m['id']=='gen4' else NetworkEvaluator(m['path']) for m in both];agents=[ChoiceSearch(policy,500,m['width'],6,value_evaluator=v) for m,v in zip(both,evaluators)]
  state=State();game=dict(id=cmd['session']+'-'+str(number),number=number,models=both,latest_seat=seat,same_hash=both[0]['sha256']==both[1]['sha256'],komi=4,budget_ms=500,max_depth=6,moves=[],evaluations=[],started=time.time(),status='thinking',done=False)
  def publish(status):
   game.update(status=status,at=time.time(),done=state.done,frame=dict(boards=[list(cells_of(b)) for b in state.boards],scores=[state.score(p) for p in (0,1)],turn=state.turn,done=state.done));write(R/'state.json',game)
  while active() and not state.done:
   publish('thinking');p=state.turn;m=agents[p].act(state,random.Random(number*1000+len(game['moves'])));stats=agents[p].stats
   raw=None if m is None else [m.piece,m.orientation,m.row,m.col]
   values=stats.get('root_scores') or [];value=max(values) if values and not stats.get('fallback',True) else None
   game['evaluations'].append(dict(player=p,model=both[p]['id'],sha256=both[p]['sha256'],unit=both[p]['unit'],value=value,depth=stats.get('depth'),komi=4));play(state,m,validate=True);game['moves'].append(raw);publish('finished' if state.done else 'pass' if m is None else 'placed')
   if not state.done and not pause(float(read(R/'command.json').get('pace',1))):break
  game['complete']=state.done
  if state.done:game['result']=dict(scores=game['frame']['scores'],blue_margin=state.score(0)-state.score(1)-4)
  publish('finished' if state.done else 'stopped');write(R/(game['id']+'.json'),game)
  if not state.done or not pause(3):return
  number+=1
if __name__=='__main__':
 limits()
 try:
  if '--scan' in sys.argv:registry()
  else:run()
 except Exception as e:
  write(R/'error.json',dict(at=time.time(),error=type(e).__name__+': '+str(e)));raise
