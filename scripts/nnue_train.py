"""CPU fitting with validation early stopping and full restart state."""
import copy,json,random,time,hashlib
from pathlib import Path
import numpy as np
import torch
from blokus.nnue_cpu import SparseNet
from nnue_data import ROOT,read,write,sha

def atomic_save(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');torch.save(d,tmp);tmp.replace(p)
def validation(net,x,y,base,mask,batch):
 ids=np.flatnonzero(mask);total=0.
 with torch.inference_mode():
  for j in range(0,len(ids),batch):
   q=ids[j:j+batch];v=net(torch.from_numpy(x[q]).float(),torch.from_numpy(base[q]));total+=float((v-torch.from_numpy(y[q])).abs().sum())
 return total/len(ids)
def train(seed,generation=0):
 torch.set_num_threads(1);plan=read(ROOT/'plan.json');cfg=plan['training'];deadline=plan['deadline_utc_epoch']
 result=ROOT/f'models/g{generation}-{seed}.json'
 if result.exists():raise RuntimeError('Completed fitting already exists; no rerun')
 if generation!=0:raise NotImplementedError('Continuation data must be audited before fitting')
 torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
 data=np.load(ROOT/'historical.npz');x,y,base,game=(data[k] for k in ['x','y','base','game']);meta=read(ROOT/'historical.json')
 splitpath=ROOT/'initial-split.json'
 split=read(splitpath);valgames=np.asarray(split['validation_game_ids'],np.int32)
 val=np.isin(game,valgames);trainids=np.flatnonzero(~val)
 counts=np.bincount(game);weight=1/counts[game].clip(1);weight=weight/weight[~val].mean()
 net=SparseNet();opt=torch.optim.Adam(net.parameters(),lr=cfg['learning_rate']);rng=np.random.default_rng(seed)
 best=float('inf');selected=None;best_epoch=-1;stale=0;steps=0;history=[];started=time.perf_counter()
 for epoch in range(cfg['max_epochs']):
  if time.time()>=deadline:break
  ids=rng.permutation(trainids);net.train();loss_sum=0.;n=0;et=time.perf_counter()
  for j in range(0,len(ids),cfg['batch']):
   if time.time()>=deadline:break
   q=ids[j:j+cfg['batch']];opt.zero_grad();pred=net(torch.from_numpy(x[q]).float(),torch.from_numpy(base[q]));loss=((((pred-torch.from_numpy(y[q]))/32)**2)*torch.from_numpy(weight[q]).float()).mean()
   if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
   loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step();steps+=1;loss_sum+=loss.item()*len(q);n+=len(q)
  net.eval();mae=validation(net,x,y,base,val,cfg['batch']);history.append({'epoch':epoch+1,'loss':loss_sum/max(1,n),'validation_mae':mae,'seconds':time.perf_counter()-et,'updates':steps,'positions':n})
  ck={'model':copy.deepcopy(net.state_dict()),'optimizer':opt.state_dict(),'torch_rng':torch.get_rng_state(),'numpy_rng':np.random.get_state(),'python_rng':random.getstate(),'shuffle_rng':rng.bit_generator.state,'epoch':epoch+1,'updates':steps,'seed':seed,'generation':generation,'history':history,'plan_sha256':sha(ROOT/'plan.json'),'data_sha256':meta['sha256'],'split_sha256':sha(splitpath),'device':'cpu'}
  atomic_save(ROOT/f'models/g{generation}-{seed}-last.pt',ck)
  if mae<best:
   best=mae;best_epoch=epoch+1;stale=0;selected=copy.deepcopy(ck);atomic_save(ROOT/f'models/g{generation}-{seed}.pt',selected)
  else:stale+=1
  print(json.dumps({'stage':'initial-cpu-training','seed':seed,**history[-1]}),flush=True)
  if epoch+1>=cfg['min_epochs'] and stale>=cfg['patience']:break
 write(result,{'seed':seed,'generation':generation,'epochs':len(history),'updates':steps,'best_epoch':best_epoch,'validation_mae':best,'training_plus_validation_wall_seconds':time.perf_counter()-started,'training_unique_games':int(len(meta['games'])-len(valgames)),'validation_unique_games':len(valgames),'history':history,'model_sha256':sha(ROOT/f'models/g{generation}-{seed}.pt')})

def split():
 p=ROOT/'initial-split.json'
 if p.exists():return
 meta=read(ROOT/'historical.json');groups={}
 for i,g in enumerate(meta['games']):
  d=read(g['path']);prefix=d['prefix'];key=hashlib.sha256(json.dumps(prefix).encode()).hexdigest()
  # Entire prefix and both seats stay together. Standard games are a single group.
  groups.setdefault(key,[]).append(i)
 validation=[]
 for k,ids in groups.items():
  if int(k[:8],16)%10==0:validation.extend(ids)
 write(p,{'validation_game_ids':sorted(validation),'training_game_count':len(meta['games'])-len(validation),'group_count':len(groups),'split_rule':'sha256 full opening prefix modulo10 equals0 => validation; same prefix and seat pairs together; each position already unique across corpus','corpus_sha256':meta['sha256']})
if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int);args=parser.parse_args();split()
 if args.seed:train(args.seed)

def continue_fit(seed,generation):
 torch.set_num_threads(1);cfg=read(ROOT/'plan.json')['training'];deadline=read(ROOT/'plan.json')['deadline_utc_epoch']
 result=ROOT/f'models/g{generation}-{seed}.json'
 if result.exists():raise RuntimeError('Completed generation fit exists')
 previous=ROOT/f'models/g{generation-1}-{seed}.pt';parent=torch.load(previous,map_location='cpu',weights_only=False)
 net=SparseNet();net.load_state_dict(parent['model']);opt=torch.optim.Adam(net.parameters(),lr=cfg['learning_rate']);opt.load_state_dict(parent['optimizer'])
 rng=np.random.default_rng(seed+generation*1000);torch.manual_seed(seed+generation*1000);random.seed(seed+generation*1000)
 old=np.load(ROOT/'historical.npz');holdout=read(ROOT/'initial-split.json')['validation_game_ids'];mask=~np.isin(old['game'],holdout)
 data=np.load(ROOT/f'new-through-g{generation}.npz');val=np.load(ROOT/'validation.npz')
 x=np.concatenate([old['x'][mask],data['x']]);y=np.concatenate([old['y'][mask],data['y']]);base=np.concatenate([old['base'][mask],data['base']]);og=old['game'][mask];ng=data['game']
 ow=1/np.bincount(og)[og];nw=1/np.bincount(ng)[ng];w=np.concatenate([ow/ow.sum(),nw/nw.sum()]);w*=len(w)/2
 vm=np.ones(len(val['y']),bool);net.eval();best=validation(net,val['x'],val['y'],val['base'],vm,cfg['batch']);parent_mae=best
 # Parent retention records parent optimizer/RNG, no fake updates claimed.
 atomic_save(ROOT/f'models/g{generation}-{seed}.pt',parent)
 best_epoch=0;stale=0;history=[];steps=0;start=time.perf_counter()
 for epoch in range(cfg['max_epochs']):
  if time.time()>=deadline:break
  ids=rng.permutation(len(y));et=time.perf_counter();net.train();loss_sum=0.;n=0
  for j in range(0,len(ids),cfg['batch']):
   if time.time()>=deadline:break
   q=ids[j:j+cfg['batch']];opt.zero_grad();pred=net(torch.from_numpy(x[q]).float(),torch.from_numpy(base[q]));loss=(((pred-torch.from_numpy(y[q]))/32).square()*torch.from_numpy(w[q]).float()).mean()
   if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
   loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step();steps+=1;n+=len(q);loss_sum+=loss.item()*len(q)
  net.eval();mae=validation(net,val['x'],val['y'],val['base'],vm,cfg['batch']);history.append({'epoch':epoch+1,'validation_mae':mae,'loss':loss_sum/max(1,n),'updates':steps,'seconds':time.perf_counter()-et})
  ck={'model':copy.deepcopy(net.state_dict()),'optimizer':opt.state_dict(),'torch_rng':torch.get_rng_state(),'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'shuffle_rng':rng.bit_generator.state,'generation':generation,'seed':seed,'epoch':epoch+1,'updates':steps,'history':history,'parent_sha256':sha(previous),'plan_sha256':sha(ROOT/'plan.json'),'new_data_sha256':sha(ROOT/f'new-through-g{generation}.npz'),'device':'cpu'}
  atomic_save(ROOT/f'models/g{generation}-{seed}-last.pt',ck)
  if mae<best:best=mae;best_epoch=epoch+1;stale=0;atomic_save(ROOT/f'models/g{generation}-{seed}.pt',ck)
  else:stale+=1
  print(json.dumps({'stage':'continuation-cpu-training','generation':generation,'seed':seed,**history[-1]}),flush=True)
  if epoch+1>=cfg['min_epochs'] and stale>=cfg['patience']:break
 write(result,{'generation':generation,'seed':seed,'best_epoch':best_epoch,'parent_retained':best_epoch==0,'parent_mae':parent_mae,'validation_mae':best,'epochs':len(history),'updates':steps,'history':history,'training_plus_validation_wall_seconds':time.perf_counter()-start,'model_sha256':sha(ROOT/f'models/g{generation}-{seed}.pt')})
