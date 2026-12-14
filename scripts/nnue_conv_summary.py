"""Summarize saved final matches, group intervals and real timing tails."""
import sys,time,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from nnue_data import read
from nnue_summary import aggregate,values
from collections import defaultdict
R=Path('artifacts/nnue-conv-depth')
def costs(ds,side):
 rows=[r for d in ds for r in d['stats'] if (r['player']==d['task']['seat'])==side];out={'moves':len(rows)}
 for key in ['elapsed_ms','nodes','depth','visits','visited_max_ply','completed_visited_max_ply','policy_seconds','value_seconds','accumulator_seconds']:
  v=np.array([r[key] for r in rows if key in r]);
  if len(v):out[key]={'n':len(v),'mean':float(v.mean()),'median':float(np.median(v)),'p95':float(np.percentile(v,95)),'max':float(v.max())}
 out['overrun_counts']={str(x):sum(r['elapsed_ms']>x for r in rows) for x in [500,505,525,550,1000]};out['completed_depth48']=sum(r['depth']==48 for r in rows);out['completed_depth6']=sum(r['depth']==6 for r in rows);out['nodes_per_wall_second']=sum(r['nodes'] for r in rows)/(sum(r['elapsed_ms'] for r in rows)/1000)
 return out
def main():
 assert read(R/'audit.json')['success'];assert not (R/'results.json').exists();start=time.perf_counter();ds=[read(p) for p in sorted((R/'games').glob('*.json.gz'))];out={}
 for op in ['g10-cap6','g10-cap48']:
  d=[r for r in ds if r['task']['opponent']==op];v=aggregate(d);v.pop('costs');v['costs']={'optimized':costs(d,True),'opponent':costs(d,False)};v['by_seed']={str(s):{k:v for k,v in aggregate([r for r in d if r['task']['seed']==s]).items() if k!='costs'} for s in [1751401,1751402,1751403]};v['by_seat']={str(s):{k:v for k,v in aggregate([r for r in d if r['task']['seat']==s]).items() if k!='costs'} for s in [0,1]};out[op]=v
 matched={cap:{(d['task']['group'],d['task']['seed'],d['task']['seat']):values(d) for d in ds if d['task']['max_depth']==cap} for cap in [6,48]}
 assert matched[6].keys()==matched[48].keys();groups=defaultdict(list)
 for k,v in matched[48].items():groups[k[0]].append(v-matched[6][k])
 a=np.asarray([np.mean(v,axis=0) for v in groups.values()]);rng=np.random.default_rng(751214);samples=a[rng.integers(len(a),size=(10000,len(a)))].mean(axis=1)
 paired={'order':['win_rate','score_rate','mean_margin'],'mean':a.mean(axis=0).tolist(),'cluster95':np.percentile(samples,[2.5,97.5],axis=0).T.tolist(),'groups':len(a),'note':'cap48 minus cap6, same model/policy/time/width/opponent and matched opening/seed/seat assignments; never reselect implementation.'}
 (R/'results.json').write_text(json.dumps({'opponents':out,'cap48_minus_cap6':paired,'seconds':time.perf_counter()-start,'selection':read(R/'implementation-selection.json'),'limitations':['Shared host; soft500ms limits, report tails.','Nodes count evaluator entries, not unique positions.','g10 has no measured actual visited ply; do not invent it.','Fixed-depth2 speed ratio does not imply identical wall-clock depth or strength. Stage1 results use other starts and are known evidence, not paired controls.','Selected native policy is approximate float32: fixed development gates passed, not bit/rank exact. No quantized weights or model training.']},indent=2));print({k:(v['win_rate'],v['score_rate'],v['mean_margin']) for k,v in out.items()})
if __name__=='__main__':main()
