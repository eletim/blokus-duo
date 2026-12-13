"""Audit saved research games once after computation; never run matches."""
import gzip,hashlib,json,time
from pathlib import Path
import torch
from blokus.engine import State,Move,play,is_legal,legal_moves
from blokus.g10_frozen import verify,info
from nnue_data import ROOT,read,write,sha,state_hash

def audit():
 assert read(ROOT/'status.json')['stage']=='computation-complete','Calculation not complete'
 assert not (ROOT/'audit.json').exists(),'Audit already exists; inspect saved result'
 start=time.perf_counter();verify()
 from nnue_campaign import jobs
 openings=read(ROOT/'openings.json');expected={}
 tasks=jobs('validation',0,openings['validation'])
 for g in range(6):tasks+=jobs('benchmark',g,openings['selection'],'g10',True)
 for g in range(1,6):tasks+=jobs('train',g,openings[f'train-g{g}'])
 tasks+=jobs('final',0,openings['final'],'g10',True)
 tasks+=jobs('standard',0,[{'group':'standard','prefix':[]}],'g10',True)
 expected={t['id']:t for t in tasks};assert len(expected)==len(tasks)
 assert read(ROOT/'campaign-start.json')['plan_sha256']==sha(ROOT/'plan.json')
 for p,h in read(ROOT/'campaign-source.json')['files'].items():assert sha(p)==h,p
 accepted=set();trainkeys=set();traces=set();groups=set();trainmeta=[]
 for g in range(1,6):
  d=read(ROOT/f'train-g{g}.json');assert d['unique_games']==2000
  accepted.update(d['paths']);groups.update(read(p)['task']['group'] for p in d['paths'])
  keys=set(read(ROOT/f'train-g{g}-keys.json.gz'));assert not keys&trainkeys
  trainkeys.update(keys);assert not traces&set(d['traces']);traces.update(d['traces']);trainmeta.append({'generation':g,'unique_games':2000,'positions':len(keys)})
 valkeys=set(read(ROOT/'validation-keys.json.gz'));assert not trainkeys&valkeys
 historical=set(read(ROOT/'historical-keys.json.gz'));assert not trainkeys&historical
 evaluation_overlap={};counts={};records=[]
 for p in sorted((ROOT/'games').glob('*.json.gz')):
  d=read(p);t=d['task'];assert t==expected.pop(t['id']);assert d['moves'][:len(t['prefix'])]==t['prefix'];s=State();ks=set();assert t['seed'] in [1751401,1751402,1751403]
  assert d['baseline']==info(t['seed'])
  expected_generation=(t['generation']-1 if t['split']=='train' else t['generation'])
  if t['split'] in ['final','standard']:expected_generation=read(ROOT/'selection.json')['selected_generations'][str(t['seed'])]
  assert d['model_sha256']==sha(ROOT/f"models/g{expected_generation}-{t['seed']}.pt")
  assert t['budget_ms']==(100 if t['split'] in ['train','validation'] else 500)
  assert t['depth']==(4 if t['split'] in ['train','validation'] else 6)
  for ply,m in enumerate(d['moves']):
   if ply>=len(t['prefix']) and not s.done:ks.add(state_hash(s))
   mv=Move(*m) if m is not None else None
   assert (is_legal(s,mv) if mv is not None else not legal_moves(s)),(str(p),ply)
   play(s,mv,validate=False)
  assert s.done and [s.score(0),s.score(1)]==d['scores']
  assert d['adjusted_first_margin']==s.score(0)-s.score(1)-4
  assert d['trace_sha256']==hashlib.sha256(json.dumps(d['moves']).encode()).hexdigest()
  counts[t['split']]=counts.get(t['split'],0)+1
  if t['split'] in ['benchmark','final','standard']:
   evaluation_overlap[p.name]={'new_training_shared':len(ks&trainkeys),'historical_shared':len(ks&historical),'validation_shared':len(ks&valkeys)}
  records.append({'path':str(p),'sha256':sha(p),'split':t['split'],'teacher':str(p) in accepted})
 assert not expected,'Missing planned tasks'
 assert len(accepted)==10000 and counts['final']==768 and counts['standard']==6
 checkpoints=[]
 for g in range(6):
  for seed in [1751401,1751402,1751403]:
   meta=read(ROOT/f'models/g{g}-{seed}.json');p=ROOT/f'models/g{g}-{seed}.pt';ck=torch.load(p,map_location='cpu',weights_only=False)
   assert sha(p)==meta['model_sha256']
   assert all(torch.isfinite(v).all() for v in ck['model'].values())
   assert all(k in ck for k in ['optimizer','torch_rng','python_rng','shuffle_rng'])
   if g and meta['parent_retained']:
    parent=torch.load(ROOT/f'models/g{g-1}-{seed}.pt',map_location='cpu',weights_only=False)
    assert all(torch.equal(v,parent['model'][k]) for k,v in ck['model'].items())
   last=ROOT/f'models/g{g}-{seed}-last.pt';lc=torch.load(last,map_location='cpu',weights_only=False)
   assert all(torch.isfinite(v).all() for v in lc['model'].values())
   assert all(k in lc for k in ['optimizer','torch_rng','numpy_rng','python_rng','shuffle_rng'])
   for state in lc['optimizer']['state'].values():
    assert all(not torch.is_tensor(v) or torch.isfinite(v).all() for v in state.values())
   checkpoints.append({'last_path':str(last),'last_sha256':sha(last),'path':str(p),'sha256':sha(p),'parent_retained':meta.get('parent_retained',False)})
 write(ROOT/'audit.json',{'success':True,'seconds':time.perf_counter()-start,'counts':counts,'accepted_new_unique_games':10000,'new_unique_positions':len(trainkeys),'training':trainmeta,'evaluation_shared_states':evaluation_overlap,'checkpoints':checkpoints,'records':records,'note':'Evaluation intersections reported explicitly; standard initial diagnostic is not independent. If final intersects teachers, report contamination and do not claim independent test.'})
if __name__=='__main__':audit()
