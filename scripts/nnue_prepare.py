"""Freeze split starts and bounded conditions before learning / outcome inspection."""
import copy,gzip,json,random,time,hashlib
from pathlib import Path
from blokus.engine import State,play,legal_moves
from blokus.g10_frozen import verify,info
from nnue_data import ROOT,OLD,read,write,sha,state_hash
from nnue_game import raw

def prepare():
 assert not (ROOT/'plan.json').exists(),'Plan immutable; do not prepare twice'
 t=time.time();verify();forbidden=set(read(OLD/'komi4-depth/forbidden-start-keys.json.gz'))
 # Include the completed depth study, which postdates that preflight cache.
 sources=[{'path':str(OLD/'komi4-depth/forbidden-start-keys.json.gz'),'sha256':sha(OLD/'komi4-depth/forbidden-start-keys.json.gz')}]
 for p in sorted((OLD/'komi4-depth/games').glob('*.json.gz')):
  d=read(p);s=State()
  for m in d['moves']:
   forbidden.add(state_hash(s));play(s,__import__('blokus.engine',fromlist=['Move']).Move(*m) if m else None,validate=False)
 starts={};used=set();rng=random.Random(6713001)
 for split,n in [('validation',128),('selection',64),('final',128)]+[(f'train-g{g}',1100) for g in range(1,6)]:
  starts[split]=[];attempt=0
  while len(starts[split])<n and attempt<n*20:
   attempt+=1;s=State();moves=[]
   for _ in range([8,10,12][len(starts[split])%3]):
    qs=legal_moves(s);m=rng.choice(qs).move if qs else None;play(s,m,validate=False);moves.append(raw(m))
   k=state_hash(s)
   if s.done or k in forbidden or k in used:continue
   used.add(k);starts[split].append({'group':split+'-'+str(len(starts[split])),'prefix':moves,'start_key':k})
  assert len(starts[split])==n
 write(ROOT/'openings.json',starts)
 probe=read(ROOT/'generation-probe.json')
 write(ROOT/'plan.json',{'created_at':t,'deadline_utc_epoch':1797218981.85,'deadline_note':'2026-12-14 03:29:41 UTC; 24h from first formal start report, no extension','baseline':[info(s) for s in [1751401,1751402,1751403]],'model':{'features':483,'accumulator':128,'head':32,'parameters':66113,'weight_bytes_float32':264452,'dtype':'float32','quantization':False},'generation':{'generations':5,'new_unique_teacher_games_per_generation':2000,'target':10000,'maximum_attempts_per_generation':2200,'workers':8,'budget_ms':100,'max_depth':4,'width':8,'noise_root_probability':.15,'selfplay':'current model same seed both sides; paired openings/seat assignments; separate RNG per task','opening':'uniform legal 8/10/12 ply, all fixed beforehand'},'training':{'device':'cpu','threads':1,'seeds':[1751401,1751402,1751403],'max_epochs':20,'min_epochs':5,'patience':3,'batch':1024,'learning_rate':.001,'target':'real terminal komi-adjusted mover points; MSE divided by32 squared','initial':'historical accepted training trajectories only, group-based10% validation; shared positions unique','continuation':'equal mixture old and new accumulated games by per-game mass; validation MAE checkpoint; parent retention allowed','model_selection':'minimum fixed new validation MAE independently perseed over g0..g5; never use final scores to select'},'evaluation':{'primary_budget_ms':500,'additional_2s':False,'depth':6,'width':8,'final_groups':128,'games':768,'standard_diagnostic_games':6,'selection_groups':64,'benchmark_games_per_generation':384,'opponent':'same-seed frozen g10, same500ms,width8,depth6','ci':'resample opening groups, preserve all3seeds and bothseats; win/all and draw.5 separate'},'old_sources':sources,'old_forbidden_states':len(forbidden),'openings_sha256':sha(ROOT/'openings.json'),'start_overlap_old':0,'start_overlap_between_splits':0,'probe_generation':probe,'estimate':'8 workers; generation upper bound ~1.6h at40moves x100ms x11000 /8; CPU fit and evaluation plus audits planned within24h; prediction depends on throughput, no outcome-driven sample changes','stop':'absolute deadline, nonfinite update, invalid move, hash mismatch or split leakage; preserve checkpoints, no automatic restart or indefinite reserve'})
 print('plan fixed',len(used),'starts')
if __name__=='__main__':prepare()
