"""New independent development trajectories, never final-test starts."""
import sys,json,random,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from blokus.engine import State,legal_moves,play
r=Path('artifacts/nnue-conv-depth');assert not (r/'development.json').exists();rows=[];start=time.perf_counter()
for game in range(32):
 rng=random.Random(7512148000+game);s=State();prefix=[]
 while not s.done:
  qs=legal_moves(s)
  if len(prefix)%4==0 or not qs:rows.append({'game':game,'prefix':list(prefix),'turn':s.turn,'legal':len(qs),'phase':'pass' if not qs else ('early' if len(prefix)<12 else 'middle' if len(prefix)<28 else 'late')})
  m=rng.choice(qs).move if qs else None;play(s,m,validate=True);prefix.append([m.piece,m.orientation,m.row,m.col] if m else None)
 rows.append({'game':game,'prefix':prefix,'turn':s.turn,'legal':0,'phase':'terminal'})
(r/'development.json').write_text(json.dumps(rows));print(len(rows),time.perf_counter()-start)
