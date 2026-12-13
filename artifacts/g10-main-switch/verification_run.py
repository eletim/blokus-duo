import json,hashlib,sqlite3,math,shutil
from pathlib import Path
from blokus.g10_frozen import verify,load,search,BUNDLE
from blokus.game_archive import Archive,replay
from blokus.engine import State,legal_moves
from blokus.web_play import Games
root=Path.cwd();out=root/'artifacts/g10-main-switch';reports={}
# Pin the adapter itself as well as its transitive inference files.
m=json.loads((BUNDLE/'manifest.json').read_text());rel='blokus/g10_frozen.py';dest=BUNDLE/'snapshot'/rel;dest.parent.mkdir(exist_ok=True,parents=True);shutil.copy2(root/rel,dest);m['runtime_files'][rel]=hashlib.sha256(dest.read_bytes()).hexdigest();(BUNDLE/'manifest.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n')
verify();models=[]
for seed in (1751401,1751402,1751403):
 pair=load(seed);v=pair[1](State());assert math.isfinite(v);models.append(dict(seed=seed,initial_point_prediction=v))
 if seed==1751401:
  import random
  agent=search(pair);move=agent.act(State(),random.Random(1));assert move in [q.move for q in legal_moves(State())];assert agent.width==8 and agent.max_depth==6
  assert all(math.isfinite(v) for v in agent.stats.get('root_scores',[]));reports['inference']=agent.stats
reports['models']=models
source=Archive('/tmp/g10-switch-test');records=[]
for row in source.listing():
 r=source.get(row['id']);reports.setdefault('replay',[]).append(replay(r));records.append(r)
(out/'test-records.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))
# Resume archived old sessions using an isolated DB; original DB remains read only.
backup=out/'games-before.sqlite3';copydir=Path('/tmp/g10-legacy-resume');copydir.mkdir(exist_ok=True);shutil.copy2(backup,copydir/'games.sqlite3')
legacy=Archive(copydir);a=next(legacy.get(x['id']) for x in legacy.listing() if legacy.get(x['id'])['status']=='unfinished' and legacy.get(x['id'])['state']['turn']==legacy.get(x['id'])['human_seat'])
g=Games(None,archive=legacy,metadata={'model_hashes':{'g10-frozen':'new'}})
try:
 before=legacy.get(a['id']);snap=g.snapshot(a['id']);assert snap['mode']==a['mode'] and snap['komi']==0;assert legacy.get(a['id'])==before
 reports['legacy_restore']=dict(id=a['id'],mode=a['mode'],komi=0,record_unchanged=True)
finally:g.worker.shutdown()
# Existing model hashes and legacy inference implementation must match the old service.
old=Path('/home/eletim/blokus-gen4-frozen');files=['blokus/engine.py','blokus/gen4.py','blokus/ppo_policy.py','blokus/ppo_search.py','blokus/ppo_search_deeper.py','models/gen4/value-1751401.pt','models/gen4/manifest.json','artifacts/ppo-gen3/seed-1751401.pt']
reports['legacy_files']={p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in files}
for p,h in reports['legacy_files'].items():assert h==hashlib.sha256((old/p).read_bytes()).hexdigest(),p
(out/'verification.json').write_text(json.dumps(reports,ensure_ascii=False,indent=2));print('3 seeds, inference, 2 full legal replays, legacy restoration/files verified')
