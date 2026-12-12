"""Read-only progress for the frozen-model search-time experiment."""
import json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]/'artifacts/komi4-depth'
def data():
 out={}
 for name in ['plan','status','preflight','results','audit']:
  p=ROOT/(name+'.json')
  if p.exists():
   value=json.loads(p.read_text())
   if name=='preflight':value={k:v for k,v in value.items() if k!='sources'}
   out[name]=value
 try:
  x=subprocess.run(['systemctl','--user','show','blokus-komi4-depth.service','-p','ActiveState','-p','MainPID'],capture_output=True,text=True,timeout=2)
  out['process']={k:v for k,v in (line.split('=',1) for line in x.stdout.splitlines() if '=' in line)}
 except (OSError,subprocess.TimeoutExpired):out['process']={}
 return out
