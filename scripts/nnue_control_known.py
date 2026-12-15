"""Extend known trajectories with the now-complete preceding campaign and new development."""
from pathlib import Path
from nnue_integrated_known import known_states as earlier
from nnue_data import read,state_hash
from blokus.engine import State,Move,play
def known_states():
 assert read('artifacts/nnue-integrated/status.json')['stage']=='computation-complete'
 known=earlier()
 def add(moves):
  s=State()
  for m in moves:known.add(state_hash(s));play(s,Move(*m) if m else None,validate=False)
  known.add(state_hash(s))
 for p in Path('artifacts/nnue-integrated/games').glob('*.json.gz'):add(read(p)['moves'])
 for row in read('artifacts/nnue-native-control/development.json'):add(row['prefix'])
 for row in read('artifacts/nnue-native-control/validation.json')['trajectories']:add(row['moves'])
 return known
