"""Finite CPU research games; immutable task IDs, no production mutation."""
import copy,gzip,hashlib,json,random,time
from pathlib import Path
import torch
from blokus.engine import State,Move,play,legal_moves
from blokus.g10_frozen import load,info
from blokus.nnue_cpu import SparseNet,IncrementalEvaluator
from blokus.nnue_search import IncrementalSearch
from blokus.choice_search import ChoiceSearch

class TimedEvaluator:
 def __init__(self, evaluator):self.evaluator=evaluator;self.seconds=0.
 def __call__(self,s):
  start=time.perf_counter();v=self.evaluator(s);self.seconds+=time.perf_counter()-start;return v

def raw(m):return None if m is None else [m.piece,m.orientation,m.row,m.col]
def run(task,checkpoint,out):
 torch.set_num_threads(1);out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
 if out.exists():raise RuntimeError('Game already exists; reconcile ledger instead of re-running')
 seed=task['seed'];policy,baseline=load(seed);baseline=TimedEvaluator(baseline);net=SparseNet()
 if checkpoint:net.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['model'])
 ev=IncrementalEvaluator(net)
 candidate=IncrementalSearch(policy,task['budget_ms'],8,task['depth'],value_evaluator=ev)
 opponent=ChoiceSearch(policy,task['budget_ms'],8,task['depth'],value_evaluator=baseline) if task['opponent']=='g10' else IncrementalSearch(policy,task['budget_ms'],8,task['depth'],value_evaluator=ev)
 rng=random.Random(task['rng']);s=State();moves=copy.deepcopy(task['prefix']);stats=[]
 for m in moves:play(s,Move(*m) if m else None,validate=False)
 start=time.perf_counter()
 while not s.done:
  planpath=Path('artifacts/cpu-nnue/plan.json')
  if planpath.exists() and time.time()>=json.loads(planpath.read_text())['deadline_utc_epoch']:
   partial={'task':task,'moves':moves,'stats':stats,'rng':rng.getstate(),'checkpoint':str(checkpoint),'stage':'deadline-partial'}
   out.with_suffix('.partial.json').write_text(json.dumps(partial));raise TimeoutError('absolute campaign deadline')
  agent=candidate if s.turn==task['seat'] else opponent
  baseline.seconds=0.;m=agent.act(s,rng);st=copy.deepcopy(agent.stats);st['player']=s.turn;st['ply']=len(moves)
  if agent is opponent and task['opponent']=='g10':st['value_seconds']=baseline.seconds;st['value_time_includes_features']=True
  roots=st.get('root_moves') or [];override=bool(roots and rng.random()<task.get('noise',0))
  if override:
   q=rng.choice(roots);m=Move(*q) if q else None
  st['exploration_override']=override;st['played_move']=raw(m);stats.append(st)
  play(s,m,validate=False);moves.append(raw(m))
 d={'task':task,'moves':moves,'scores':[s.score(0),s.score(1)],'adjusted_first_margin':s.score(0)-s.score(1)-4,'stats':stats,'seconds':time.perf_counter()-start,'baseline':info(seed),'model_sha256':hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest() if checkpoint else 'untrained-probe','trace_sha256':hashlib.sha256(json.dumps(moves).encode()).hexdigest(),'rng_final':rng.getstate()}
 tmp=out.with_suffix('.tmp')
 with gzip.open(tmp,'wt') as f:json.dump(d,f)
 tmp.replace(out);return {'seconds':d['seconds'],'plies':len(stats),'path':str(out)}
if __name__=='__main__':
 root=Path('artifacts/cpu-nnue');results=[]
 for i in range(2):
  results.append(run({'id':f'probe-{i}','seed':1751401,'budget_ms':100,'depth':4,'opponent':'self','rng':713100+i,'seat':i,'prefix':[],'noise':.15},None,root/f'probe-game-{i}.json.gz'))
 (root/'generation-probe.json').write_text(json.dumps({'games':results,'teacher_games':0,'untrained':True},indent=2));print(results)
