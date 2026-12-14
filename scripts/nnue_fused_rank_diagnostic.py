"""Inspect rejected algebraic factorization near ties, never select by final games."""
import sys,json,os,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch,numpy as np
from blokus.g10_frozen import load
from blokus.nnue_policy_fast import FactoredPolicy
from blokus.ppo_policy import collate
from blokus.engine import State,Move,play
R=Path('artifacts/nnue-fused');assert not (R/'rank-diagnostic.json').exists();torch.set_num_threads(1);rows=[]
with torch.inference_mode():
 for seed in [1751401,1751402,1751403]:
  p,_=load(seed);f=FactoredPolicy(p.model)
  for i,row in enumerate(json.loads(Path('artifacts/nnue-speed/development.json').read_text())):
   s=State()
   for m in row['prefix']:play(s,Move(*m) if m else None,validate=False)
   if s.done:continue
   obs,qs=p._observation(s);args=collate([obs],'cpu');a=p.model(*args)[0][0];b=f(*args)[0][0];ao=a.argsort(descending=True);bo=b.argsort(descending=True);n=len(a);changed=(ao!=bo).nonzero().reshape(-1).tolist();pairs=[{'rank':j,'old_index':int(ao[j]),'factor_index':int(bo[j]),'old_scores':[float(a[ao[j]]),float(a[bo[j]])],'factor_scores':[float(b[ao[j]]),float(b[bo[j]])]} for j in changed[:16]]
   rows.append({'seed':seed,'index':i,'phase':row['phase'],'candidates':n,'max_abs_logit_error':float((a-b).abs().max()),'rank_changes':len(changed),'top8_order_equal':torch.equal(ao[:8],bo[:8]),'top8_set_equal':set(ao[:8].tolist())==set(bo[:8].tolist()),'boundary_gap':float(a[ao[7]]-a[ao[8]]) if n>8 else None,'near_ties_1e7':int(((a[ao][:-1]-a[ao][1:]).abs()<=1e-7).sum()),'examples':pairs})
(R/'rank-diagnostic.json').write_text(json.dumps({'rows':rows,'selected':False,'reason':'Any changed candidate order fails fixed exact gate; no tolerance relaxation, no final match use.'},indent=2));print('rank mismatches',sum(x['rank_changes']>0 for x in rows),'top8 order mismatch',sum(not x['top8_order_equal'] for x in rows))
