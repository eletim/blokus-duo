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
 policy=ROOT.parent/'nnue-policy'
 def policyread(n):
  p=policy/n
  return json.loads(p.read_text()) if p.exists() else None
 conv=ROOT.parent/'nnue-conv-depth'
 def convread(n):
  p=conv/n
  return json.loads(p.read_text()) if p.exists() else None
 integrated=ROOT.parent/'nnue-integrated'
 def integratedread(n):
  p=integrated/n
  return json.loads(p.read_text()) if p.exists() else None
 control=ROOT.parent/'nnue-native-control'
 def controlread(n):
  p=control/n
  return json.loads(p.read_text()) if p.exists() else None
 return {'native_control':{'status':controlread('status.json'),'measurement':controlread('measurement-summary.json'),'results':controlread('results.json'),'audit_complete':bool((controlread('audit.json') or {}).get('success'))},'integrated':{'status':integratedread('status.json'),'measurement':integratedread('measurement-summary.json'),'results':integratedread('results.json'),'audit_complete':bool((integratedread('audit.json') or {}).get('success'))},'conv_depth':{'status':convread('status.json'),'measurement':convread('measurement-summary.json'),'results':convread('results.json'),'audit_complete':bool((convread('audit.json') or {}).get('success'))},'policy_native':{'status':policyread('status.json'),'measurement':policyread('measurement-summary.json'),'results':policyread('results.json'),'audit_complete':bool((policyread('audit.json') or {}).get('success'))},'fused':{'status':fusedread('status.json'),'measurement':fusedread('measurement-summary.json'),'results':fusedread('results.json'),'audit_complete':bool((fusedread('audit.json') or {}).get('success'))},'speed':{'status':speedread('status.json'),'selection':speedread('implementation-selection.json'),'results':speedread('results.json'),'audit_complete':bool((speedread('audit.json') or {}).get('success'))}} | {k:read(v) for k,v in {'status':'status.json','results':'results.json','audit':'audit.json','selection':'selection.json'}.items() if k!='audit'} | {'audit_complete':bool((read('audit.json') or {}).get('success'))}
