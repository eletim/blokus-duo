"""Summarize saved final matches, group intervals and real timing tails."""
import sys,time,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from nnue_data import read
from nnue_summary import aggregate
R=Path('artifacts/nnue-native-control')
def costs(ds,side):
 rows=[r for d in ds for r in d['stats'] if (r['player']==d['task']['seat'])==side];out={'moves':len(rows)}
 for key in ['elapsed_ms','nodes','depth','visits','visited_max_ply','completed_visited_max_ply','policy_seconds','value_seconds','accumulator_seconds','nn_policy_calls','native_cache_bytes','native_cache_entries','native_move_count','native_cache_probes']:
  v=np.array([r[key] for r in rows if key in r]);
  if len(v):out[key]={'n':len(v),'mean':float(v.mean()),'median':float(np.median(v)),'p95':float(np.percentile(v,95)),'max':float(v.max())}
 out['overrun_counts']={str(x):sum(r['elapsed_ms']>x for r in rows) for x in [500,505,525,550,1000]};out['completed_depth48']=sum(r['depth']==48 for r in rows);out['completed_depth6']=sum(r['depth']==6 for r in rows);out['nodes_per_wall_second']=sum(r['nodes'] for r in rows)/(sum(r['elapsed_ms'] for r in rows)/1000)
 policy_time=sum(r.get('policy_seconds',0) for r in rows)
 out['policy_calls_per_policy_second']=sum(r.get('nn_policy_calls',0) for r in rows)/policy_time if policy_time>0 and all('policy_seconds' in r for r in rows) else None
 return out
def main():
 assert read(R/'audit.json')['success'];assert not (R/'results.json').exists();start=time.perf_counter();ds=[read(p) for p in sorted((R/'games').glob('*.json.gz'))];out={}
 for op in ['previous-integrated','g10']:
  d=[r for r in ds if r['task']['opponent']==op];v=aggregate(d);v.pop('costs');v['costs']={'optimized':costs(d,True),'opponent':costs(d,False)};v['by_seed']={str(s):{k:v for k,v in aggregate([r for r in d if r['task']['seed']==s]).items() if k!='costs'} for s in [1751401,1751402,1751403]};v['by_seat']={str(s):{k:v for k,v in aggregate([r for r in d if r['task']['seat']==s]).items() if k!='costs'} for s in [0,1]};out[op]=v
 (R/'results.json').write_text(json.dumps({'opponents':out,'seconds':time.perf_counter()-start,'selection':read(R/'implementation-selection.json'),'limitations':['Shared host; soft500ms limits, report tails.','Nodes count evaluator entries, not unique positions.','g10 has no measured actual visited ply; do not invent it.','Fixed-depth2 speed ratio does not imply identical wall-clock depth or strength. Stage1 results use other starts and are known evidence, not paired controls.','Inherited approximation to Torch remains; selected integration is exact relative to preceding convolution policy in development. No quantized weights or model training.']},indent=2));print({k:(v['win_rate'],v['score_rate'],v['mean_margin']) for k,v in out.items()})
if __name__=='__main__':main()
