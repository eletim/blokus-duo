"""Read-only progress for the frozen-model search-time experiment."""
import json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]/'artifacts/komi4-depth'
def data():
 out={}
 for name in ['plan','status','preflight','results','audit','archive-summary']:
  p=ROOT/(name+'.json')
  if p.exists():
   value=json.loads(p.read_text())
   if name=='preflight':value={k:v for k,v in value.items() if k!='sources'}
   out[name]=value
 p=ROOT/'archives/verification.json'
 if p.exists():out['archive_verification']=json.loads(p.read_text())
 try:
  x=subprocess.run(['systemctl','--user','show','blokus-komi4-depth.service','-p','ActiveState','-p','MainPID'],capture_output=True,text=True,timeout=2)
  out['process']={k:v for k,v in (line.split('=',1) for line in x.stdout.splitlines() if '=' in line)}
 except (OSError,subprocess.TimeoutExpired):out['process']={}
 return out


def game(key):
 from .console import read_json,frames
 results=json.loads((ROOT/'results.json').read_text())
 allowed={e[side]['id'] for e in results['examples'] for side in ('baseline','candidate')}
 if key not in allowed:raise KeyError('保存された比較例を選んでください')
 d=read_json(ROOT/'games'/(key+'.json.gz'))
 return dict(id=key,task=d['task'],frames=frames(d['moves'],d['scores']),moves=d['moves'],stats=d['stats'],prefix_plies=len(d['prefix']))
