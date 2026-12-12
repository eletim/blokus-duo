"""One final read-only replay/audit of this campaign, never search/training."""
import collections,hashlib,json,time
from pathlib import Path
from scripts.komi4_depth_campaign import R,replay
from scripts.komi4_width8_next import read,write,sha,state_hash,baseline
from blokus.engine import State,Move,play

def run():
 assert not (R/'audit.json').exists(),'Audit exists; do not repeat'
 assert read(R/'status.json')['stage'] in ('computation-complete','deadline-stopped'),'Wait for campaign stop'
 start=time.time();plan=read(R/'plan.json');pre=read(R/'preflight.json');tasks={t['id']:t for t in read(R/'tasks.json')}
 assert sha(R/'tasks.json')==pre['tasks_sha256'] and sha(R/'plan.json')==pre['plan_sha256']
 assert sha(R/'openings.json')==pre['openings_sha256']
 for seed,h in plan['models'].items():assert sha(baseline(int(seed)))==h
 for p,h in read(R/'execution-source.json')['files'].items():assert sha(p)==h
 forbidden=set(read(R/'forbidden-start-keys.json.gz'));assert sha(R/'forbidden-start-keys.json.gz')==pre['forbidden_sha256']
 traces=collections.defaultdict(list);foreign=collections.Counter();foreign_examples=[];starts={};games={};manifest=[]
 for path in sorted((R/'games').glob('*.json.gz')):
  d=read(path);t=d['task'];assert t==tasks[path.name.removesuffix('.json.gz')];assert d['model_sha256']==plan['models'][str(t['seed'])]
  assert d['prefix']==t['prefix'] and d['moves'][:len(t['prefix'])]==t['prefix'];assert len(d['stats'])==len(d['moves'])-len(t['prefix'])
  s=State();decisions={};shared=[]
  for ply,m in enumerate(d['moves']):
   assert not s.done
   if ply==len(t['prefix']) and t['split']=='main':
    h=state_hash(s);assert h not in forbidden;starts.setdefault(t['group'],set()).add(h)
   if ply>=len(t['prefix']):
    st=d['stats'][ply-len(t['prefix'])];assert st['ply']==ply and st['player']==s.turn and st['played_move']==m
    h=state_hash(s)
    if t['split']=='main' and h in forbidden:shared.append(dict(ply=ply,state=h))
    if s.turn==t['seat']:
     assert st['agent']=='candidate';assert st['depth']<=t['condition']['cap'];assert st['completed_max_visited_ply']<=st['max_visited_ply']
     assert st['stages']==list(range(2,st['depth']+1,2));assert len(st['iteration_metrics'])==len(st['stages'])
     decisions[h]=dict(ply=ply,move=m,depth=st['depth'],visited=st['completed_max_visited_ply'],elapsed_ms=st['elapsed_ms'])
   play(s,Move(*m) if m is not None else None,validate=True)
  assert s.done and d['scores']==[s.score(0),s.score(1)]
  assert d['adjusted_first_margin']==s.score(0)-s.score(1)-4
  assert d['trace_sha256']==hashlib.sha256(json.dumps(d['moves']).encode()).hexdigest()
  traces[d['trace_sha256']].append(t['id']);manifest.append(dict(path=str(path),sha256=sha(path)))
  foreign['positions']+=len(shared);foreign['games']+=bool(shared)
  if shared and len(foreign_examples)<20:foreign_examples.append(dict(id=t['id'],states=shared))
  k=(t['group'],t['seed'],t['seat'],t['opponent']['id']);games.setdefault(k,{})[t['condition']['id']]=dict(id=t['id'],decisions=decisions,margin=d['adjusted_first_margin']*(1 if t['seat']==0 else -1),split=t['split'])
 assert all(len(v)==1 for v in starts.values()) and len({next(iter(v)) for v in starts.values()})==len(starts)
 pairs=[]
 for k,conditions in sorted(games.items()):
  if 'time500' not in conditions:continue
  b=conditions['time500']
  for c,a in conditions.items():
   if c=='time500':continue
   common=sorted(b['decisions'].keys()&a['decisions'].keys(),key=lambda h:b['decisions'][h]['ply'])
   changed=[h for h in common if b['decisions'][h]['move']!=a['decisions'][h]['move']]
   first=changed[0] if changed else None
   pairs.append(dict(group=k[0],seed=k[1],seat=k[2],opponent=k[3],condition=c,split=a['split'],baseline_id=b['id'],candidate_id=a['id'],shared_candidate_states=len(common),changed_moves=len(changed),first_change=dict(state=first,baseline=b['decisions'][first],candidate=a['decisions'][first]) if first else None,margin_change=a['margin']-b['margin']))
 write(R/'move-comparisons.json',pairs);write(R/'games-manifest.json',manifest)
 write(R/'audit.json',dict(at=time.time(),success=True,legal_replayed_games=len(manifest),planned_games=len(tasks),missing_games=sorted(set(tasks)-{Path(x['path']).name.removesuffix('.json.gz') for x in manifest}),model_and_source_hashes_verified=True,unique_main_starts=len(starts),start_overlap_with_history=0,post_start_historical_state_intersections=dict(foreign),historical_intersection_examples=foreign_examples,shared_trajectory_sets=[ids for ids in traces.values() if len(ids)>1],unique_trajectories=len(traces),move_comparisons_sha256=sha(R/'move-comparisons.json'),games_manifest_sha256=sha(R/'games-manifest.json'),seconds=time.time()-start,interpretation='Success denotes task/hash/legal replay/scoring/metric consistency. Post-start historical-state intersections and identical trajectories are explicitly enumerated, not claimed absent. No match is regenerated or excluded on outcome. Shared-state move changes are conditional on paths meeting; not an unbiased all-position move-change rate.'))
 print('Audit saved',len(manifest),'games; historical intersections',dict(foreign))
if __name__=='__main__':run()
