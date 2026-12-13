"""Saved game aggregation; opening-cluster intervals, no model reselection."""
import json,time
from collections import defaultdict
import numpy as np
from nnue_data import ROOT,read,write

def values(d):
 margin=d['adjusted_first_margin']*(1 if d['task']['seat']==0 else -1)
 return np.array([float(margin>0),float(margin>0)+.5*float(margin==0),float(margin)])
def aggregate(games):
 grouped=defaultdict(list)
 for d in games:grouped[d['task']['group']].append(values(d))
 a=np.asarray([np.mean(v,axis=0) for v in grouped.values()]);rng=np.random.default_rng(671367)
 samples=a[rng.integers(len(a),size=(10000,len(a)))].mean(axis=1)
 intervals=np.percentile(samples,[2.5,97.5],axis=0).T.tolist()
 v=np.asarray([values(d) for d in games]);margin=v[:,2]
 costs={}
 for side in ['candidate','g10']:
  rows=[s for d in games for s in d['stats'] if (s['player']==d['task']['seat'])==(side=='candidate')]
  costs[side]={'moves':len(rows)}
  for key in ['elapsed_ms','nodes','depth','nn_value_calls','value_seconds','policy_seconds','accumulator_seconds']:
   x=np.asarray([s[key] for s in rows if key in s],float)
   if len(x):costs[side][key]={'n':len(x),'mean':float(x.mean()),'p50':float(np.median(x)),'p95':float(np.percentile(x,95)),'max':float(x.max())}
  costs[side]['over_500ms']=sum(s['elapsed_ms']>500 for s in rows)
 return {'games':len(games),'groups':len(grouped),'wins':int((margin>0).sum()),'draws':int((margin==0).sum()),'losses':int((margin<0).sum()),'win_rate':float(v[:,0].mean()),'score_rate':float(v[:,1].mean()),'mean_margin':float(margin.mean()),'cluster95':dict(zip(['win_rate','score_rate','mean_margin'],intervals)),'costs':costs,'ci_note':'Opening clusters retain all seeds/seats. Standard-start repetitions are descriptive only.'}
def summary():
 assert read(ROOT/'audit.json')['success']
 assert not (ROOT/'results.json').exists(),'Already summarized'
 metadata=[read(ROOT/f'models/g{g}-{seed}.json') for g in range(6) for seed in [1751401,1751402,1751403]]
 times={p.stem:read(p) for p in ROOT.glob('*-timing.json')}
 accounting={'epochs':sum(m['epochs'] for m in metadata),'optimizer_updates':sum(m['updates'] for m in metadata),'cpu_training_plus_validation_worker_seconds':sum(m['training_plus_validation_wall_seconds'] for m in metadata),'stage_wall_times':times,'campaign_wall_seconds':read(ROOT/'status.json')['at']-read(ROOT/'campaign-start.json')['at'],'note':'Worker training+validation wall sums overlap across 3 concurrent seeds; not CPU core time or GPU time. Generation/evaluation wall times use 8 workers.'}
 records=[read(p) for p in sorted((ROOT/'games').glob('*.json.gz'))];out={}
 for g in range(6):
  games=[d for d in records if d['task']['split']=='benchmark' and d['task']['generation']==g];assert len(games)==384;out[str(g)]=aggregate(games)
 final=[d for d in records if d['task']['split']=='final'];assert len(final)==768
 details={}
 for seed in [1751401,1751402,1751403]:details[str(seed)]=aggregate([d for d in final if d['task']['seed']==seed])
 for seat in [0,1]:details['seat'+str(seat)]=aggregate([d for d in final if d['task']['seat']==seat])
 # Matched difference of generation5 vs0, preserving exact group/seed/seat identities.
 matched={}
 for g in [0,5]:matched[g]={(d['task']['group'],d['task']['seed'],d['task']['seat']):values(d) for d in records if d['task']['split']=='benchmark' and d['task']['generation']==g}
 assert matched[0].keys()==matched[5].keys()
 groups=defaultdict(list)
 for k,v in matched[5].items():groups[k[0]].append(v-matched[0][k])
 a=np.asarray([np.mean(v,axis=0) for v in groups.values()]);rng=np.random.default_rng(671368);samples=a[rng.integers(len(a),size=(10000,len(a)))].mean(axis=1)
 write(ROOT/'results.json',{'accounting':accounting,'benchmark':out,'final':aggregate(final),'final_details':details,'g5_minus_g0':{'mean':a.mean(axis=0).tolist(),'cluster95':np.percentile(samples,[2.5,97.5],axis=0).T.tolist(),'order':['win_rate','score_rate','mean_margin']},'selection':read(ROOT/'selection.json'),'standard_diagnostic':aggregate([d for d in records if d['task']['split']=='standard']),'new_unique_teacher_games':10000,'complete_at':time.time(),'limitations':['New validation retained29 groups after duplicate-pair exclusion, not128.','Value architecture and search tree/amount both change under equal wall-clock; no pure speed or pure depth causal claim.','g10 is a fixed comparator, not a claim against every AI.']})
if __name__=='__main__':summary()
