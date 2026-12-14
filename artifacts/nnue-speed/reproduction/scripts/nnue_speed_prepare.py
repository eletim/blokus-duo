"""Freeze development states from known records; no matches or training."""
import sys,random,json,gzip,copy,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from blokus.engine import State,Move,play,legal_moves
R=Path('artifacts/nnue-speed')
def main():
 assert not (R/'development.json').exists()
 paths=sorted(Path('artifacts/cpu-nnue/games').glob('final-*.json.gz'));rng=random.Random(751214);rng.shuffle(paths);buckets={k:[] for k in ['early','middle','late','pass','terminal','many']};seen=set()
 for p in paths:
  with gzip.open(p,'rt') as f:d=json.load(f)
  s=State();prefix=[]
  for m in d['moves']+[None]:
   k=str((s.boards,s.remaining,s.last,s.turn,s.passes))
   qs=legal_moves(s);phase='terminal' if s.done else 'pass' if not qs else 'early' if len(prefix)<14 else 'middle' if len(prefix)<28 else 'late'
   if k not in seen:
    row=dict(prefix=copy.deepcopy(prefix),phase=phase,legal_count=len(qs),source=str(p));seen.add(k)
    if len(buckets[phase])<12:buckets[phase].append(row)
    elif len(qs)>100 and len(buckets['many'])<12:row['phase']='many';buckets['many'].append(row)
   if s.done:break
   play(s,Move(*m) if m else None,validate=False);prefix.append(m)
  if all(len(v)==12 for v in buckets.values()):break
 rows=sum(buckets.values(),[]);assert len(rows)==72,{k:len(v) for k,v in buckets.items()}
 (R/'development.json').write_text(json.dumps(rows,indent=2));print({k:len(v) for k,v in buckets.items()})
if __name__=='__main__':main()
