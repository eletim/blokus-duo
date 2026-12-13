"""Read-only continuation progress and atomically completed teacher records."""
import gzip,json
from pathlib import Path
R=Path('artifacts/komi4-width8-next')
def read(p):return json.loads(p.read_text())
def groups():return [f'train-g{g}' for g in range(11,21)]
def games(group):
 if group not in groups():return []
 return sorted((R/'games').glob(group+'-*.json.gz'))
def teacher_info(task):
 g=task['generation'];p=R/f'train-g{g}-acceptance.json';a=read(p) if p.exists() else {};identity=task['id']
 rejected={r['id']:r['reason'] for r in a.get('rejected',[])}
 meta=R/f'features/train-g{g}.json';ids=set(read(meta)['game_ids']) if meta.exists() else set()
 trained=all((R/f'training/g{g}-{s}.json').exists() for s in [1751401,1751402,1751403])
 status='除外：'+rejected[identity] if identity in rejected else '採用済み・3seed学習済み' if identity in ids and trained else '採用済み・学習未完' if identity in a.get('accepted',[]) else '学習候補・採否未確定'
 return dict(status=status,generation=g,model_generation=g-1,role='teacher',trained=identity in ids and trained,manifest=str(meta if identity in ids else p) if p.exists() else None)
def data():
 out={n:read(R/(n+'.json')) if (R/(n+'.json')).exists() else None for n in ['plan','status','source-data','learning-progress','unique-progress','baseline-validation','selection','prediction-test','results','audit']}
 out['benchmarks']=[read(R/f'benchmark-{g}-summary.json') for g in range(10,21) if (R/f'benchmark-{g}-summary.json').exists()]
 out['training']=[read(p) for p in sorted((R/'training').glob('*.json'))]
 out['generated_training_games']=sum(len(games(g)) for g in groups())
 out['campaign']='width8-next';out['baseline_generation']=10;out['baseline_unique_games']=66000
 return out
