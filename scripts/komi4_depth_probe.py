"""Bounded timing probe on known saved positions; never learning or new evaluation."""
import json,time,random,hashlib,gzip
from pathlib import Path
import torch
from blokus.engine import State,Move,play
from blokus.gen4 import load
from blokus.margin_network import NetworkEvaluator
from blokus.depth_probe_search import DepthProbeSearch
R=Path('artifacts/komi4-depth')
def run():
 torch.set_num_threads(1)
 target=R/'probe.json';assert not target.exists(),'Probe already saved; do not repeat'
 paths=sorted(Path('artifacts/komi4-width8-next/games').glob('train-g20-*.json.gz'))[:2]
 results=[];start=time.time()
 for seed in [1751401,1751402,1751403]:
  policy,_=load(seed,'native');model=Path(f'artifacts/komi4-width8-next/models/g10-{seed}.pt');ev=NetworkEvaluator(str(model))
  for path in paths:
   with gzip.open(path,'rt') as f:game=json.load(f)
   for ply in [8,20,32]:
    s=State()
    for m in game['moves'][:ply]:play(s,None if m is None else Move(*m))
    if s.done:continue
    runs=[]
    for ms,cap in [(500,6),(500,48),(2000,48),(5000,48)]:
     a=DepthProbeSearch(policy,ms,8,cap,value_evaluator=ev);m=a.act(s,random.Random(1857001));runs.append(dict(ms=ms,cap=cap,move=None if m is None else [m.piece,m.orientation,m.row,m.col],stats=a.stats))
    results.append(dict(seed=seed,model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),source=str(path),ply=ply,runs=runs));print(seed,path.name,ply,[x['stats']['depth'] for x in runs],flush=True)
 target.write_text(json.dumps(dict(started_at=start,finished_at=time.time(),purpose='known-position timing only, not independent win-rate evidence',results=results),indent=2))
if __name__=='__main__':run()
