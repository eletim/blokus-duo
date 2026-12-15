"""Reserve genuinely new final starts without playing evaluation games."""
import sys,time,json,random,gzip,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from blokus.engine import State,Move,play,legal_moves
from nnue_data import read,sha,state_hash,OLD
R=Path('artifacts/nnue-integrated');assert not (R/'openings.json').exists();start=time.perf_counter()
cache=OLD/'komi4-depth/forbidden-start-keys.json.gz';forbidden=set(read(cache));sources=[{'path':str(cache),'sha256':sha(cache)}]
for root in [OLD/'komi4-depth/games',Path('artifacts/cpu-nnue/games'),Path('artifacts/nnue-speed/games'),Path('artifacts/nnue-fused/games'),Path('artifacts/nnue-policy/games'),Path('artifacts/nnue-conv-depth/games')]:
 for p in sorted(root.glob('*.json.gz')):
  d=read(p);s=State()
  for m in d['moves']:
   forbidden.add(state_hash(s));play(s,Move(*m) if m else None,validate=False)
  forbidden.add(state_hash(s))
 sources.append({'path':str(root),'count':len(list(root.glob('*.json.gz')))})
for source in [R/'development.json',Path('artifacts/nnue-policy/development.json'),Path('artifacts/nnue-conv-depth/development.json'),Path('artifacts/nnue-speed/development.json')]:
 for row in read(source):
  s=State()
  for m in row['prefix']:play(s,Move(*m) if m else None,validate=False)
  forbidden.add(state_hash(s))
rng=random.Random(821216128);rows=[];used=set()
while len(rows)<128:
 s=State();prefix=[]
 for _ in range([8,10,12][len(rows)%3]):
  qs=legal_moves(s);m=rng.choice(qs).move if qs else None;play(s,m,validate=False);prefix.append([m.piece,m.orientation,m.row,m.col] if m else None)
 k=state_hash(s)
 if s.done or k in forbidden or k in used:continue
 used.add(k);rows.append({'group':f'integrated-final-{len(rows):03}','prefix':prefix,'start_key':k})
(R/'openings.json').write_text(json.dumps(rows,indent=2));(R/'preflight.json').write_text(json.dumps({'seconds':time.perf_counter()-start,'known_states':len(forbidden),'groups':128,'overlap':0,'sources':sources,'openings_sha256':sha(R/'openings.json')},indent=2));print('reserved128; knownstates',len(forbidden))
