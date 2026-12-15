"""Read existing training/evaluation/development trajectories; never generate games."""
from pathlib import Path
from blokus.engine import State,Move,play
from nnue_data import read,state_hash,OLD
ROOT=Path('artifacts/nnue-integrated')
def known_states():
 known=set(read(OLD/'komi4-depth/forbidden-start-keys.json.gz'))
 for root in [OLD/'komi4-depth/games']+[Path('artifacts')/x/'games' for x in ['cpu-nnue','nnue-speed','nnue-fused','nnue-policy','nnue-conv-depth']]:
  for p in root.glob('*.json.gz'):
   s=State()
   for m in read(p)['moves']:known.add(state_hash(s));play(s,Move(*m) if m else None,validate=False)
   known.add(state_hash(s))
 for root in ['nnue-speed','nnue-policy','nnue-conv-depth','nnue-integrated']:
  for row in read(Path('artifacts')/root/'development.json'):
   s=State()
   for m in row['prefix']:known.add(state_hash(s));play(s,Move(*m) if m else None,validate=False)
   known.add(state_hash(s))
 for row in read(ROOT/'validation.json')['trajectories']:
  s=State()
  for m in row['moves']:known.add(state_hash(s));play(s,Move(*m) if m else None,validate=False)
  known.add(state_hash(s))
 return known
