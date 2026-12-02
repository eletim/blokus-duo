"""Audit completed g11–20 continuation artifacts without regenerating or training."""
import collections,hashlib,json,time
from pathlib import Path
import torch
from blokus.engine import State,Move,play,legal_moves
from scripts.komi4_width8_next import read,write,sha,state_hash,SEEDS
R=Path('artifacts/komi4-width8-next')
def run():
 start=time.monotonic();assert read(R/'status.json')['stage']=='computation-complete'
 plan=read(R/'plan.json');assert sha(R/'tasks.json')==plan['tasks_sha256'];tasks={t['id']:t for t in read(R/'tasks.json')}
 source=read(R/'source-data.json');traces=[];train=set()
 for item in source['sources']:
  p=Path(item['path']);assert sha(p)==item['sha256'];m=read(p.with_suffix('.json'));traces.extend(m['traces']);train.update(m['keys'])
 accepted=set()
 for g in range(11,21):
  m=read(R/f'features/train-g{g}.json');assert sha(R/f'features/train-g{g}.npz')==m['sha256'];assert m['unique_games']==3300
  a=read(R/f'train-g{g}-acceptance.json');assert set(m['game_ids'])==set(a['accepted']);accepted.update(a['accepted']);traces.extend(m['traces']);train.update(m['keys'])
 assert len(traces)==len(set(traces))==99000
 val=set(read(R/'features/validation.json')['keys']);test=set(read(R/'features/test.json')['keys']);assert not train&val and not train&test and not val&test
 known=set(read(R/'historical-evaluation-keys.json.gz'));assert not known&val and not known&test
 models={}
 for p in sorted((R/'models').glob('*.pt')):
  ck=torch.load(p,map_location='cpu',weights_only=False);assert ck['komi']==4 and all(torch.isfinite(v).all() for v in ck['model'].values())
  if p.stem.endswith('-last'):assert all(k in ck for k in ['optimizer','scheduler','numpy_rng','torch_rng','cuda_rng'])
  elif not p.stem.startswith('g10-'):
   r=read(R/'training'/(p.stem+'.json'));assert sha(p)==r['sha256'];best=float('inf');epoch=None
   for h in r['history']:
    if h['validation']['mae']<best-1e-4:best=h['validation']['mae'];epoch=h['epoch']
   assert ck['epoch']==epoch==r['selected_epoch']
  else:assert sha(p)==plan['baseline_models'][str(ck['seed'])]
  models[p.name]=sha(p)
 assert len(models)==63
 selection=read(R/'selection.json');scores=[read(R/f'selection-{g}-score.json') for g in range(10,21)];assert selection['generation']==max(scores,key=lambda x:(x['point_rate'],-x['generation']))['generation']
 paths=sorted((R/'games').glob('*.json.gz'));ids={p.name[:-8] for p in paths};assert ids<=tasks.keys();assert all(t['id'] in ids for t in tasks.values() if t['split']!='train');assert accepted<=ids
 counts=collections.Counter();keys=collections.defaultdict(set);overlaps={};standard={};manifest={};selection_points=collections.defaultdict(list)
 for i,p in enumerate(paths):
  d=read(p);t=d['task'];assert t==tasks[t['id']];s=State();hits=collections.Counter();split=t['split'];isstd=split in ['standard','standard-baseline','benchmark-standard'];evalgame=split not in ['train','validation','test']
  expected_g=(t['generation']-1 if split=='train' else t['generation'] if split in ['benchmark','selection','benchmark-standard'] else selection['generation'] if split in ['final','standard'] else 10)
  assert d['model_sha256']==models[f'g{expected_g}-{t["seed"]}.pt']
  for ply,m in enumerate(d['moves']):
   if ply>=len(d['prefix']) and evalgame:
    k=state_hash(s);keys[split].add(k)
    for name,ks in [('teacher',train),('prediction-validation',val),('prediction-test',test),('known-evaluation',known)]:
     if k in ks:hits[name]+=1
   if m is None:assert not legal_moves(s)
   play(s,Move(*m) if m is not None else None,validate=m is not None)
  assert s.done and [s.score(j) for j in [0,1]]==d['scores'];assert s.score(0)-s.score(1)-4==d['adjusted_first_margin'];assert hashlib.sha256(json.dumps(d['moves']).encode()).hexdigest()==d['trace_sha256']
  if hits:(standard if isstd else overlaps)[t['id']]=dict(hits)
  if split=='selection':
   v=d['adjusted_first_margin']*(1 if t['seat']==0 else -1);selection_points[t['generation']].append(1 if v>0 else .5 if v==0 else 10)
  counts[split]+=1;manifest[p.name]=sha(p)
  if i%2000==0:print(json.dumps(dict(audited=i,total=len(paths))),flush=True)
 for g,points in selection_points.items():assert len(points)==768 and sum(points)/len(points)==scores[g-10]['point_rate']
 intersections={f'{a}/{b}':len(keys[a]&keys[b]) for a,b in [('benchmark','selection'),('benchmark','final'),('selection','final')]}
 # Baseline and selected final intentionally share paired starts; standards are known diagnostics.
 result=dict(at=time.time(),success=not overlaps and not any(intersections.values()),games=len(paths),counts=dict(counts),models=models,unique_teacher_games=99000,teacher_unique_positions=len(train),nonstandard_overlaps=overlaps,between_evaluation_splits=intersections,standard_known_diagnostics=standard,seconds=time.monotonic()-start,meaning='All saved moves legally replayed; standard initial-board overlap retained as known diagnostic, never independent held-out evidence.')
 write(R/'game-manifest.json',manifest);write(R/'audit.json',result);print(json.dumps({k:v for k,v in result.items() if k not in ['models','standard_known_diagnostics','nonstandard_overlaps']}));assert result['success'],'Investigate overlaps before continuing'
if __name__=='__main__':torch.set_num_threads(1);run()
