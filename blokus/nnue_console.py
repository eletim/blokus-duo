"""Read-only research dashboard data. Does not load models or start jobs."""
import json
from pathlib import Path
ROOT=Path('/home/eletim/blokus-cpu-nnue/artifacts/cpu-nnue')
def data():
 def read(name):
  p=ROOT/name
  return json.loads(p.read_text()) if p.exists() else None
 speed=ROOT.parent/'nnue-speed'
 def speedread(n):
  p=speed/n
  return json.loads(p.read_text()) if p.exists() else None
 fused=ROOT.parent/'nnue-fused'
 def fusedread(n):
  p=fused/n
  return json.loads(p.read_text()) if p.exists() else None
 return {'fused':{'status':fusedread('status.json'),'measurement':fusedread('measurement-summary.json'),'results':fusedread('results.json'),'audit_complete':bool((fusedread('audit.json') or {}).get('success'))},'speed':{'status':speedread('status.json'),'selection':speedread('implementation-selection.json'),'results':speedread('results.json'),'audit_complete':bool((speedread('audit.json') or {}).get('success'))}} | {k:read(v) for k,v in {'status':'status.json','results':'results.json','audit':'audit.json','selection':'selection.json'}.items() if k!='audit'} | {'audit_complete':bool((read('audit.json') or {}).get('success'))}
