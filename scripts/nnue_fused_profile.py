"""New stage profile; never replays prior performance experiments."""
import os,sys,time,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch,numpy as np
from blokus.g10_frozen import load
from blokus.engine import State,Move,play,legal_moves
from blokus.ppo_native import scan,observe
from blokus.ppo_policy import collate
from blokus.nnue_policy_fast import CachedPolicy,FactoredPolicy
R=Path('artifacts/nnue-fused');assert not (R/'profile.json').exists();torch.set_num_threads(1);os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});rows=[];start=time.perf_counter()
def bench(f):
 for _ in range(5):f()
 v=[]
 for _ in range(31):
  t=time.perf_counter_ns();f();v.append((time.perf_counter_ns()-t)/1000)
 return {'median_us':float(np.median(v)),'p95_us':float(np.percentile(v,95))}
p,_=load();m=p.model;fp=CachedPolicy(p)
with torch.inference_mode():
 for i,row in enumerate(json.loads(Path('artifacts/nnue-speed/development.json').read_text())):
  s=State()
  for move in row['prefix']:play(s,Move(*move) if move else None,validate=False)
  if s.done:continue
  obs,qs=p._observation(s);b,st,x,cells,mask=collate([obs],'cpu');f=m.conv(b.float());g=m.global_net(f);count=(cells!=196).sum(-1).clamp_min(1).unsqueeze(-1);pos=m.position(cells).sum(-2)/count;flat=torch.nn.functional.pad(f.flatten(2),(0,1));idx=cells.reshape(1,1,-1).expand(-1,8,-1);local=flat.gather(2,idx).reshape(1,8,len(x[0]),5).sum(-1).transpose(1,2)/count;sg=torch.cat((g,st),-1);parts=torch.cat((sg[:,None].expand(-1,len(x[0]),-1),x,pos,local),-1);hidden=m.policy[0](parts);activated=torch.tanh(hidden);logits=m(b,st,x,cells,mask)[0]
  funcs={'python_legal':lambda:legal_moves(s),'native_scan_only':lambda:scan(s,False),'native_scan_pack':lambda:scan(s,True),'observation_all':lambda:p._observation(s),'tensor_pack':lambda:collate([obs],'cpu'),'conv':lambda:m.conv(b.float()),'global':lambda:m.global_net(f),'position_gather':lambda:m.position(cells).sum(-2)/count,'local_gather':lambda:flat.gather(2,idx).reshape(1,8,len(x[0]),5).sum(-1).transpose(1,2)/count,'candidate_concat':lambda:torch.cat((sg[:,None].expand(-1,len(x[0]),-1),x,pos,local),-1),'policy_linear1':lambda:m.policy[0](parts),'policy_tanh':lambda:torch.tanh(hidden),'policy_linear2':lambda:m.policy[2](activated),'rank':lambda:logits[0].argsort(descending=True),'eager_total':lambda:m(b,st,x,cells,mask),'traced_total':lambda:fp.model(b,st,x,cells,mask)}
  rows.append({'index':i,'phase':row['phase'],'legal':len(qs),'timings':{k:bench(v) for k,v in funcs.items()}})
(R/'profile.json').write_text(json.dumps({'rows':rows,'seconds':time.perf_counter()-start,'warmup':5,'repeats':31,'threads':1,'affinity':list(os.sched_getaffinity(0)),'note':'Component times are isolated prepared-input probes, not additive end-to-end totals; representative seed. Fixed 72 development states from previous phase are known.'},indent=2))
print({k:round(float(np.median([r['timings'][k]['median_us'] for r in rows])),3) for k in rows[0]['timings']})
