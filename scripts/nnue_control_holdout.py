"""Reserve unused final starts only after preceding evaluation is complete."""
import sys,time,json,random
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from blokus.engine import State,play,legal_moves
from nnue_data import read,sha,state_hash
from nnue_control_known import known_states
R=Path('artifacts/nnue-native-control');assert not (R/'openings.json').exists();assert (R/'implementation-selection.json').exists();start=time.perf_counter();forbidden=known_states();rng=random.Random(read(R/'plan.json')['final']['opening_rng']);rows=[];used=set()
while len(rows)<128:
 s=State();prefix=[]
 for _ in range([8,10,12][len(rows)%3]):
  qs=legal_moves(s);m=rng.choice(qs).move if qs else None;play(s,m,validate=False);prefix.append([m.piece,m.orientation,m.row,m.col] if m else None)
 k=state_hash(s)
 if s.done or k in forbidden or k in used:continue
 used.add(k);rows.append({'group':f'control-final-{len(rows):03}','prefix':prefix,'start_key':k})
(R/'openings.json').write_text(json.dumps(rows,indent=2));(R/'preflight.json').write_text(json.dumps({'seconds':time.perf_counter()-start,'known_states':len(forbidden),'groups':128,'overlap':0,'openings_sha256':sha(R/'openings.json')},indent=2));print('reserved128; knownstates',len(forbidden))
