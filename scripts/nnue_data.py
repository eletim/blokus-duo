"""Read-only import of accepted historical training trajectories, never evaluation."""
import gzip,hashlib,json,time
from pathlib import Path
import numpy as np
from blokus.engine import State,Move,play
from blokus.choice_search import key
from blokus.nnue_cpu import indices,point_base,FEATURES
ROOT=Path('artifacts/cpu-nnue')
OLD=Path('/home/eletim/blokus-console/artifacts')
def read(p):
 p=Path(p)
 with (gzip.open(p,'rt') if p.suffix=='.gz' else p.open()) as f:return json.load(f)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def state_hash(s):return hashlib.sha256(repr(key(s)).encode()).hexdigest()
def write(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2));tmp.replace(p)
def prepare():
 out=ROOT/'historical.npz';meta=ROOT/'historical.json'
 if out.exists() or meta.exists():raise RuntimeError('Historical import exists; inspect, do not overwrite')
 start=time.perf_counter();rows=[];targets=[];bases=[];groups=[];keys=[];sources=[];traces=set();games=[];seen=set();excluded=0
 for campaign in ['komi4-scale','komi4-trend','komi4-width8','komi4-width8-next']:
  for p in sorted((OLD/campaign/'features').glob('train-g*.json')):
   d=read(p);allowed=set(d['keys']);sources.append({'path':str(p),'sha256':sha(p)})
   for game_id in d['game_ids']:
    gamepath=OLD/campaign/'games'/(game_id+'.json.gz');g=read(gamepath)
    assert g['task']['split']=='train'
    trace=hashlib.sha256(json.dumps(g['moves']).encode()).hexdigest()
    assert trace not in traces,'historical unique game assertion'
    traces.add(trace);gid=len(games);s=State();game_positions=0
    for move in g['moves']:
     h=state_hash(s)
     if h in allowed and h not in seen:
      seen.add(h);rows.append(indices(s));bases.append(point_base(s));targets.append(g['adjusted_first_margin']*(1 if s.turn==0 else -1));groups.append(gid);keys.append(h);game_positions+=1
     else:excluded+=1
     play(s,Move(*move) if move is not None else None,validate=False)
    assert s.done and [s.score(0),s.score(1)]==g['scores']
    games.append({'path':str(gamepath),'sha256':sha(gamepath),'trace':trace,'positions':game_positions,'source':str(p)})
   print(json.dumps({'stage':'historical-import','source':p.name,'campaign':campaign,'games':len(games),'positions':len(rows)}),flush=True)
 assert len(games)==99000
 # Boolean dense storage is compact, fixed 483 features. No legal-move arrays.
 x=np.zeros((len(rows),FEATURES),np.uint8)
 for i,r in enumerate(rows):x[i,r]=1
 np.savez_compressed(out,x=x,y=np.asarray(targets,np.float32),base=np.asarray(bases,np.float32),game=np.asarray(groups,np.int32))
 with gzip.open(ROOT/'historical-keys.json.gz','wt') as f:json.dump(keys,f)
 write(meta,{'games':games,'sources':sources,'unique_games':len(games),'unique_positions':len(rows),'excluded_shared_or_disallowed_positions':excluded,'seconds':time.perf_counter()-start,'sha256':sha(out),'keys_sha256':sha(ROOT/'historical-keys.json.gz')})
if __name__=='__main__':prepare()
