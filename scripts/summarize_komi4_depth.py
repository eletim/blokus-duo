"""Read completed depth matches; never searches or trains. Partial results stay labelled."""
import collections,json,time
from pathlib import Path
import numpy as np
from scripts.komi4_width8_next import read,write
from scripts.summarize_komi4_scale import cluster_interval
from scripts.trend_paired_intervals import paired
R=Path('artifacts/komi4-depth')
def rows(ds):
 return [dict(id=d['task']['id'],group=d['task']['group'],seed=d['task']['seed'],seat=d['task']['seat'],opponent=d['task']['opponent']['id'],condition=d['task']['condition']['id'],margin=d['adjusted_first_margin']*(1 if d['task']['seat']==0 else -1),trace=d['trace_sha256'],split=d['task']['split']) for d in ds]
def stats(rr):
 if not rr:return None
 rr=[dict(r,win=float(r['margin']>0),points=float(r['margin']>0)+.5*(r['margin']==0)) for r in rr];n=len(rr)
 return dict(games=n,groups=len({r['group'] for r in rr}),wins=sum(r['margin']>0 for r in rr),draws=sum(r['margin']==0 for r in rr),losses=sum(r['margin']<0 for r in rr),win_rate=sum(r['win'] for r in rr)/n,point_rate=sum(r['points'] for r in rr)/n,mean_margin=sum(r['margin'] for r in rr)/n,ci95={k:cluster_interval(rr,k) for k in ['win','points','margin']},unique_traces=len({r['trace'] for r in rr}))
def metric(ss,key):
 a=[s[key] for s in ss if key in s]
 if not a:return None
 return dict(n=len(a),mean=float(np.mean(a)),median=float(np.median(a)),p95=float(np.quantile(a,.95)),max=float(max(a)))
def search(ss,ms,cap):
 nonpass=[s for s in ss if not s['forced_pass']]
 return dict(decisions=len(ss),forced_passes=len(ss)-len(nonpass),nonpass_metrics={k:metric(nonpass,k) for k in ['depth','completed_max_visited_ply','max_visited_ply','elapsed_ms','nodes','observation_ms','policy_nn_ms','value_ms','fallback_ms','terminal_visits']},completed_depth_hist=dict(collections.Counter(str(s['depth']) for s in nonpass)),completed_visited_ply_hist=dict(collections.Counter(str(s['completed_max_visited_ply']) for s in nonpass)),cap_reached=sum(s['depth']==cap for s in nonpass),cap_reached_with_nonterminal_leaf=sum(s['depth']==cap and bool(s['iteration_metrics'][-1]['nonterminal_leaf_visits']) for s in nonpass),timed_out=sum(s['timed_out'] for s in nonpass),over_budget=sum(s['elapsed_ms']>ms for s in ss),over_budget_5pct=sum(s['elapsed_ms']>ms*1.05 for s in ss))
def run():
 if (R/'results.json').exists():raise SystemExit('Results already saved; inspect instead of repeating')
 status=read(R/'status.json');assert status['stage'] in ('computation-complete','deadline-stopped'),'Final aggregation waits for bounded run to stop'
 plan=read(R/'plan.json');ds=[read(p) for p in sorted((R/'games').glob('*.json.gz'))];rr=rows(ds);out={};examples=[]
 for opp in ['gen4','g10']:
  out[opp]={}
  for c in plan['conditions']:
   rs=[r for r in rr if r['opponent']==opp and r['condition']==c['id'] and r['split']=='main']
   out[opp][c['id']]=dict(overall=stats(rs),seats={str(s):stats([r for r in rs if r['seat']==s]) for s in [0,1]},seeds={str(s):stats([r for r in rs if r['seed']==s]) for s in plan['seeds']},paired={})
   for base in ['legacy500','time500']:
    if base==c['id']:continue
    bs=[r for r in rr if r['opponent']==opp and r['condition']==base and r['split']=='main']
    # Only entire matched groups (all 3 seeds and both seats) enter paired inference.
    groups={r['group'] for r in bs+rs};full={g for g in groups if sum(r['group']==g for r in bs)==6 and sum(r['group']==g for r in rs)==6}
    bb=[r for r in bs if r['group'] in full];cc=[r for r in rs if r['group'] in full]
    out[opp][c['id']]['paired'][base]=paired(bb,cc) if full else None
    if base=='time500':
     lookup={(r['group'],r['seed'],r['seat']):r for r in bb}
     for label,predicate in [('better',lambda x:x>0),('unchanged',lambda x:x==0),('worse',lambda x:x<0)]:
      chosen=next(((b,a) for a in cc if (b:=lookup[(a['group'],a['seed'],a['seat'])]) and predicate(a['margin']-b['margin'])),None)
      if chosen:examples.append(dict(opponent=opp,condition=c['id'],category=label,baseline=chosen[0],candidate=chosen[1],meaning='First task-ID matched example in this category; illustrative outcome difference, not depth-only causal proof'))
 search_results={}
 for c in plan['conditions']:
  ss=[s for d in ds if d['task']['condition']['id']==c['id'] and d['task']['split']=='main' for s in d['stats'] if s['agent']=='candidate']
  search_results[c['id']]={phase:search([s for s in ss if pred(s['ply'])],c['ms'],c['cap']) for phase,pred in [('all',lambda p:True),('early_lt16',lambda p:p<16),('middle_16_27',lambda p:16<=p<28),('late_ge28',lambda p:p>=28)]}
 write(R/'results.json',dict(at=time.time(),complete=len(ds)==6192,achieved=len(ds),remaining=6192-len(ds),comparisons=out,search=search_results,standard={o:{c['id']:stats([r for r in rr if r['split']=='standard' and r['opponent']==o and r['condition']==c['id']]) for c in plan['conditions']} for o in ['gen4','g10']},examples=examples,interpretation=['Wins/all games, draws included in denominator; point rate draws0.5.','95% descriptive paired opening-group bootstrap4000 draws; 3seeds and both seats stay together; no multiple-comparison correction.','No new learning, no model selection. Additional compute changes nodes, TT/cache/pruning and actual depth; not depth-only causality.','Nominal completed iteration and visited ply differ near terminal or TT shortcuts. Forced root pass is not a searched depth0.','Standard initial is one shared group, not48 independent starts.','Outcome examples are illustrative; comparison of moves only on shared states is saved by audit.']))
 print('Saved',len(ds),'matches; complete=',len(ds)==6192)
if __name__=='__main__':run()
