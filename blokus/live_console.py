"""One shared match, bounded child process, expiring visible-panel subscriptions."""
import json,os,subprocess,threading,time,uuid
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'artifacts/viewer-live';PY='/home/eletim/blokus-duo-ai/.venv/bin/python'
def read(name):
 try:return json.loads((R/name).read_text())
 except (OSError,ValueError):return None
def write(name,d):
 R.mkdir(exist_ok=True);p=R/name;t=p.with_suffix('.tmp');t.write_text(json.dumps(d));t.replace(p)
class Live:
 def __init__(self):
  self.lock=threading.RLock();self.leases={};self.proc=None;self.scanner=None;self.reason='停止';self.last_scan=0
  # Console restart revokes prior leases; parent-death signal also kills old child.
  write('lease.json',{'expires':0});self.stop('コンソール再接続・停止中');threading.Thread(target=self.watch,daemon=True).start()
 def spawn(self,args):
  return subprocess.Popen([PY,'-m','blokus.live_worker',*args],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True,env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
 def stop(self,reason):
  write('lease.json',{'expires':0});self.reason=reason
  if self.proc and self.proc.poll() is None:
   self.proc.terminate()
   try:self.proc.wait(timeout=2)
   except subprocess.TimeoutExpired:self.proc.kill();self.proc.wait()
  state=read('state.json')
  if state and not state.get('done'):
   state.update(status='stopped',complete=False,stopped_reason=reason);write('state.json',state);write(state['id']+'.json',state)
 def watch(self):
  while True:
   with self.lock:
    for child in (self.proc,self.scanner):
     if child and child.poll() is None:
      try:
       rss=int(Path(f'/proc/{child.pid}/status').read_text().split('VmRSS:')[1].split()[0])
       if rss>2*1024*1024:
        child.kill();self.reason='メモリ上限2GiBで停止'
      except (OSError,IndexError,ValueError):pass
    if self.proc and self.proc.poll() is not None and self.reason=='共有ライブ対戦':self.stop('worker終了: '+str(self.proc.returncode))
    now=time.time();self.leases={k:v for k,v in self.leases.items() if v>now}
    if self.proc and self.proc.poll() is None and not self.leases:self.stop('閲覧期限切れ / 参照者なし')
   time.sleep(.5)
 def status(self):
  with self.lock:
   active=self.proc is not None and self.proc.poll() is None
   if not active and (not self.scanner or self.scanner.poll() is not None) and time.time()-self.last_scan>60:
    self.last_scan=time.time();self.scanner=self.spawn(['--scan'])
   registry=read('registry.json') or dict(models=[],latest=None)
   registry={**registry,'models':[{k:v for k,v in m.items() if k!='path'} for m in registry['models']]}
   state=read('state.json')
   if state:state={**state,'models':[{k:v for k,v in m.items() if k!='path'} for m in state.get('models',[])]}
   pending=[]
   if active and state:
    generation=state['models'][state['latest_seat']]['generation']
    pending=[p.stem for folder in ['komi4-width8','komi4-width8-next'] for p in (ROOT/'artifacts'/folder/'training').glob('g*-1751401.json') if int(p.stem.split('-')[0][1:])>generation]
   return dict(pending_new=bool(pending),validating=bool(self.scanner and self.scanner.poll() is None),active=active,pid=self.proc.pid if active else None,reason=self.reason,subscribers=len(self.leases),registry=registry,game=state,error=read('error.json'),lease_seconds=15,at=time.time())
 def action(self,d):
  with self.lock:
   client=d.get('client','');action=d.get('action')
   if not isinstance(client,str) or not 1<=len(client)<=100:raise ValueError('invalid subscriber')
   if action=='leave':self.leases.pop(client,None)
   elif action=='heartbeat':self.leases[client]=time.time()+15
   elif action=='stop':self.stop('利用者が停止')
   elif action=='start':
    operation=d.get('operation',client)
    handled=read('starts.json') or []
    if operation in handled:return self.status()
    if self.proc and self.proc.poll() is None:
     write('starts.json',(handled+[operation])[-256:]);return self.status()
    if self.scanner and self.scanner.poll() is None:raise ValueError('モデル検証中です。少し待って開始してください')
    reg=read('registry.json');ids=[m['id'] for m in (reg or {}).get('models',[])]
    if d.get('opponent') not in ids or not reg.get('latest'):raise ValueError('検証済みモデルを選択してください')
    self.leases[client]=time.time()+15;write('command.json',dict(session=uuid.uuid4().hex,opponent=d['opponent'],pace=1));write('lease.json',{'expires':max(self.leases.values())});(R/'error.json').unlink(missing_ok=True);(R/'state.json').unlink(missing_ok=True);self.proc=self.spawn([]);write('starts.json',(handled+[operation])[-256:]);self.reason='共有ライブ対戦'
   elif action=='pace':
    pace=float(d.get('pace',1))
    if pace not in (.25,1,2):raise ValueError('invalid pace')
    cmd=read('command.json')
    if cmd:cmd['pace']=pace;write('command.json',cmd)
   else:raise ValueError('unknown action')
   if self.leases:write('lease.json',{'expires':max(self.leases.values())})
   elif self.proc and self.proc.poll() is None:self.stop('参照者なし')
   return self.status()
_instance=None
_init_lock=threading.Lock()
def instance():
 global _instance
 with _init_lock:
  if _instance is None:_instance=Live()
 return _instance

def observation(continuation=False):
 try:
  r=subprocess.run(['systemctl','--user','show','blokus-komi4-width8-next.service' if continuation else 'blokus-komi4-width8.service','--property=ActiveState','--property=MainPID'],capture_output=True,text=True,timeout=2,check=True)
  data=dict(x.split('=',1) for x in r.stdout.splitlines() if '=' in x)
  return dict(at=time.time(),active=data.get('ActiveState'),pid=int(data.get('MainPID','0')),source='systemd user service')
 except (OSError,ValueError,subprocess.SubprocessError):return dict(at=time.time(),active='unknown',pid=None)
