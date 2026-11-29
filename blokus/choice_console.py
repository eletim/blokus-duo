"""Read-only move-choice research progress; separate from Viewer layout."""
from pathlib import Path
import json
R=Path('artifacts/komi4-choice')
def data():
 out={n:json.loads((R/(n+'.json')).read_text()) if (R/(n+'.json')).exists() else None for n in ['plan','status','source-data','selection','prediction-test','validation-summary','diagnostic-summary','results','audit']}
 out['training']=[json.loads(p.read_text()) for p in sorted((R/'training').glob('*.json'))]
 out['generated_games']=len(list((R/'games').glob('*.json.gz')))
 return out
