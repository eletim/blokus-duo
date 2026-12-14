"""Read-only legality/split/model audit after speed campaign completion."""
import sys,json,gzip,time,hashlib,collections
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from blokus.engine import State,Move,play,is_legal,legal_moves
from blokus.g10_frozen import verify,info
from nnue_data import read,sha,state_hash,OLD
R=Path('artifacts/nnue-conv-depth')
def main():
 assert read(R/'status.json')['stage']=='computation-complete';assert not (R/'audit.json').exists();start=time.perf_counter();verify()
 plan=read(R/'plan.json');selection=read(R/'implementation-selection.json')
 for p,h in selection['files'].items():assert sha(p)==h,p
 for row in plan['models'].values():assert sha(row['path'])==row['sha256']
 assert read(R/'campaign-start.json')['plan_sha256']==sha(R/'plan.json')
 tasks={t['id']:t for t in read(R/'tasks.json')};assert len(tasks)==1536
 known=set(read(OLD/'komi4-depth/forbidden-start-keys.json.gz'))
 for root in [OLD/'komi4-depth/games',Path('artifacts/cpu-nnue/games'),Path('artifacts/nnue-speed/games'),Path('artifacts/nnue-fused/games'),Path('artifacts/nnue-policy/games')]:
  for p in root.glob('*.json.gz'):
   s=State()
   for m in read(p)['moves']:known.add(state_hash(s));play(s,Move(*m) if m else None,validate=False)
   known.add(state_hash(s))
 for source in [R/'development.json',Path('artifacts/nnue-policy/development.json'),Path('artifacts/nnue-speed/development.json')]:
  for row in read(source):
   s=State()
   for m in row['prefix']:play(s,Move(*m) if m else None,validate=False)
   known.add(state_hash(s))
 groups={x['group']:x for x in read(R/'openings.json')};assert len(groups)==128 and not {x['start_key'] for x in groups.values()}&known
 counts=collections.Counter();traces=collections.defaultdict(list);records=[];overlaps=[];pairs=collections.Counter()
 for p in sorted((R/'games').glob('*.json.gz')):
  d=read(p);t=d['task'];assert t==tasks.pop(t['id']);assert t['prefix']==groups[t['group']]['prefix'];assert d['moves'][:len(t['prefix'])]==t['prefix'];assert d['model_sha256']==plan['models'][str(t['seed'])]['sha256'];assert d['baseline']==info(t['seed'])
  assert (t['budget_ms'],t['width'],t['max_depth'],t['komi_second'])==(500,8,6 if t['opponent']=='g10-cap6' else 48,4)
  s=State();keys=set()
  for i,m in enumerate(d['moves']):
   if i>=len(t['prefix']):keys.add(state_hash(s))
   move=Move(*m) if m else None;assert (is_legal(s,move) if move else not legal_moves(s)),(p,i);play(s,move,validate=False)
  assert s.done and d['scores']==[s.score(0),s.score(1)] and d['adjusted_first_margin']==s.score(0)-s.score(1)-4
  assert d['trace_sha256']==hashlib.sha256(json.dumps(d['moves']).encode()).hexdigest()
  counts[t['opponent']]+=1;pairs[(t['group'],t['seed'],t['opponent'])]+=1;traces[d['trace_sha256']].append(p.name)
  overlaps.append({'game':p.name,'known_poststart_shared':len(keys&known)});records.append({'path':str(p),'sha256':sha(p)})
 assert not tasks and all(x==2 for x in pairs.values()) and dict(counts)=={'g10-cap48':768,'g10-cap6':768}
 out=dict(success=True,seconds=time.perf_counter()-start,counts=dict(counts),known_states=len(known),start_overlap=0,poststart_overlap=overlaps,duplicate_trajectories=[v for v in traces.values() if len(v)>1],records=records,model_hashes=plan['models'],note='Repeated seed/seat outcomes stay clustered; duplicates not independent extra evidence. No model reselection.')
 (R/'audit.json').write_text(json.dumps(out,indent=2));print({k:v for k,v in out.items() if k in ['success','seconds','counts','known_states']})
if __name__=='__main__':main()
