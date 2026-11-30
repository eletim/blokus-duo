"""Read-only seq34 progress and completed width8 benchmark points."""
import json
from pathlib import Path
R=Path('artifacts/komi4-width8')
def read(p):return json.loads(p.read_text())
def groups():
 return [f'{split}-g{g}' for split in ['train','benchmark','selection','benchmark-standard'] for g in range(11)]+['final-g0','standard-g0','final-baseline-g0','standard-baseline-g0','validation-g0','test-g0']
def games(group):
 if group not in groups():return []
 return sorted((R/'games').glob(group+'-*.json.gz'))
def data():
 out={n:read(R/(n+'.json')) if (R/(n+'.json')).exists() else None for n in ['plan','status','source-data','learning-progress','unique-progress','baseline-validation','selection','prediction-test','results','audit']}
 out['benchmarks']=[read(R/f'benchmark-{g}-summary.json') for g in range(11) if (R/f'benchmark-{g}-summary.json').exists()]
 out['training']=[read(p) for p in sorted((R/'training').glob('*.json'))]
 files=list((R/'games').glob('*.json.gz'));out['generated_games']=len(files)
 out['generated_training_games']=sum(p.name.startswith('train-') for p in files)
 return out
