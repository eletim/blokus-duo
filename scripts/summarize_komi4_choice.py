"""Read-only completed-configuration summaries; never trains or selects a model."""
import argparse, collections, json, time
from pathlib import Path
import numpy as np
from scripts.summarize_komi4_scale import read, row, summarize
from scripts.trend_paired_intervals import paired
R=Path('artifacts/komi4-choice')
SEEDS=[1751401,1751402,1751403]

def phase_times(events):
 # Progress reports contain cumulative stage times; summing every report overcounts.
 stages={}
 for e in events:
  if 'completed' in e and 'seconds' in e:
   stages[e['stage']]=max(stages.get(e['stage'],0),e['seconds'])
 completed=[e for e in events if e['stage']=='computation-complete']
 final_ends=[e for e in events if e['stage'].startswith('final-') and e.get('completed')==e.get('total') and 'total' in e]
 return dict(stage_wall_seconds=stages,
  reserved_generation_seconds=stages.get('reserved-data'),
  diagnostic_and_finalization_wall_seconds=completed[-1]['at']-final_ends[-1]['at'] if completed and final_ends else None,
  validation_match_seconds=sum(v for k,v in stages.items() if k.startswith('validation-')),
  final_match_seconds=sum(v for k,v in stages.items() if k.startswith('final-')),
  total_computation_wall_seconds=completed[-1]['at']-events[0]['at'] if completed else None,
  meaning='Stage wall time for parallel jobs, not sum of game CPU times. Total includes preparation, prediction, and diagnostic overhead; training+validation is recorded separately.')

def condition(d):
 t=d['task'];return (t['group'],t['seed'],t['seat'],t['opponent'])

def matched_choices(before,after):
 a={condition(d):d for d in before};b={condition(d):d for d in after}
 if len(a)!=len(before) or len(b)!=len(after) or a.keys()!=b.keys():raise ValueError('nonidentical paired conditions')
 changes=[]
 for k,d in b.items():
  old=a[k]
  if old['prefix']!=d['prefix']:raise ValueError('different opening states')
  # Only the first actual decision has an identical board across entire games.
  # It is a candidate decision only when its seat matches the prefix side to move.
  if not d['stats'] or d['stats'][0]['agent']!='candidate':continue
  changed=old['moves'][len(old['prefix'])]!=d['moves'][len(d['prefix'])]
  changes.append(dict(group=k[0],changed=changed))
 return dict(decisions=len(changes),groups=len({r['group'] for r in changes}),
             changed=sum(r['changed'] for r in changes),rate=sum(r['changed'] for r in changes)/len(changes) if changes else None,
             meaning='First candidate decision on identical saved opening only; diverged later states are not paired.')

def search_summary(games):
 out={}
 for agent in ['candidate','gen4','prior']:
  stats=[s for g in games for s in g['stats'] if s['agent']==agent]
  if not stats:continue
  ms=[s['elapsed_ms'] for s in stats]
  out[agent]=dict(moves=len(stats),elapsed_ms=dict(mean=float(np.mean(ms)),p95=float(np.quantile(ms,.95)),max=max(ms)),
                 completed_depth=dict(collections.Counter(str(s['depth']) for s in stats)),
                 fallback=sum(s['fallback'] for s in stats),forced_pass=sum(s['forced_pass'] for s in stats))
 return out

def summarize_config(games,baseline):
 rows=[row(g) for g in games];out={}
 for opp in ['gen4','prior']:
  rr=[r for r in rows if r['opponent']==opp];bb=[row(g) for g in baseline if g['task']['opponent']==opp]
  out[opp]=dict(overall=summarize(rr),seats={str(s):summarize([r for r in rr if r['seat']==s]) for s in [0,1]},
   seeds={str(s):summarize([r for r in rr if r['seed']==s]) for s in SEEDS},
   versus_margin_w4=paired(bb,rr),same_opening_move_change=matched_choices([g for g in baseline if g['task']['opponent']==opp],[g for g in games if g['task']['opponent']==opp]))
 return dict(opponents=out,search=search_summary(games))

def complete_games(split,config,tasks):
 expected=[t for t in tasks if t['split']==split and t['config']==config]
 paths=[R/'games'/(t['id']+'.json.gz') for t in expected]
 if not expected or not all(p.exists() for p in paths):return None
 games=[read(p) for p in paths]
 for g,t in zip(games,expected):
  assert g['task']==t and t['budget_ms']==500 and t['max_depth']==6
 return games

def run(final=False):
 tasks=read(R/'tasks.json');configs=[f'{m}-w{w}' for m in ['margin','dual025','dual100'] for w in [4,8,16]]
 split='validation-match'
 if final:
  if read(R/'status.json')['stage']!='computation-complete':raise SystemExit('Final comparison not complete; no final summary written')
  chosen=read(R/'selection.json')['chosen'];configs=[f'{m}-w{w}' for m in ['margin',chosen] for w in [4,8,16]];split='final'
 baseline=complete_games(split,'margin-w4',tasks)
 if baseline is None:raise SystemExit('Baseline incomplete')
 summaries={}
 for c in configs:
  games=complete_games(split,c,tasks)
  if games is None:
   if final:raise ValueError('Missing final configuration '+c)
   continue
  summaries[c]=summarize_config(games,baseline)
  if final:
   standard=complete_games('standard',c,tasks);assert standard is not None and len(standard)==12
   summaries[c]['standard']={o:summarize([row(g) for g in standard if g['task']['opponent']==o]) for o in ['gen4','prior']}
 if final:
  for c in configs:
   width=c.split('-w')[1];family=c.split('-w')[0]
   games=complete_games(split,c,tasks)
   for label,reference in [('versus_same_width_margin','margin-w'+width),('versus_same_model_w4',family+'-w4')]:
    before=complete_games(split,reference,tasks)
    for opp in ['gen4','prior']:
     summaries[c]['opponents'][opp][label]=paired([row(g) for g in before if g['task']['opponent']==opp],[row(g) for g in games if g['task']['opponent']==opp])
 training=[read(p) for p in sorted((R/'training').glob('*.json'))]
 out=dict(at=time.time(),split=split,complete=final,komi=4,configurations=summaries,
   timing=phase_times([json.loads(line) for line in (R/'operations.jsonl').read_text().splitlines()]),
   training=dict(reused_unique_games=33000,positions=read(R/'source-data.json')['positions'],new_training_games=0,
    epochs=sum(t['epochs'] for t in training),updates=sum(t['updates'] for t in training),training_validation_wall_seconds=sum(t['seconds'] for t in training)),
   interpretation=['Validation comparisons are model selection data, not an unknown final test.',
    'Win rate is wins/all; point rate gives draws 0.5. Paired group-bootstrap CI is descriptive, not multiple-comparison corrected.',
    'Same 500ms caps and candidate width at both root/internal nodes; achieved depth and elapsed times are recorded.',
    'Gen4 was trained with komi0. Standard initial board has one group, not 3 independent seed groups. Its known historical evaluation states are a separate diagnostic, not unknown held-out evidence.'])
 path=R/('results.json' if final else 'validation-summary.json');tmp=path.with_suffix('.json.tmp');tmp.write_text(json.dumps(out,ensure_ascii=False,indent=2));tmp.replace(path)
 print(json.dumps({'split':split,'complete_configs':list(summaries),'training':out['training']}))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--final',action='store_true');run(p.parse_args().final)
