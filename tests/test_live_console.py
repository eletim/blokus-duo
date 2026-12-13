import json,time
from pathlib import Path
from blokus import live_console as m
class Child:
 pid=99999999
 def __init__(self):self.dead=False
 def poll(self):return 0 if self.dead else None
 def terminate(self):self.dead=True
 def kill(self):self.dead=True
 def wait(self,timeout=None):return 0

def setup(tmp_path,monkeypatch):
 monkeypatch.setattr(m,'R',tmp_path)
 monkeypatch.setattr(m.Live,'watch',lambda self:None)
 monkeypatch.setattr(m.Live,'spawn',lambda self,args:Child())
 live=m.Live();live.last_scan=time.time()
 m.write('registry.json',dict(models=[dict(id='g0')],latest='g0',main='g0'))
 return live

def test_idempotent_shared_start_and_last_leave(tmp_path,monkeypatch):
 live=setup(tmp_path,monkeypatch)
 live.action(dict(action='start',client='a',opponent='g0'));first=live.proc
 live.action(dict(action='start',client='b',opponent='g0'));assert live.proc is first
 live.action(dict(action='heartbeat',client='b'))
 live.action(dict(action='leave',client='a'));assert not first.dead
 live.action(dict(action='leave',client='b'));assert first.dead
 live.action(dict(action='stop',client='b'));assert first.dead

def test_partial_saved_separately(tmp_path,monkeypatch):
 live=setup(tmp_path,monkeypatch);live.action(dict(action='start',client='a',opponent='g0'))
 m.write('state.json',dict(id='testgame',done=False,moves=[None]))
 live.stop('test stop');saved=m.read('testgame.json');assert saved['complete'] is False and saved['status']=='stopped'

def test_start_rejects_unregistered(tmp_path,monkeypatch):
 import pytest
 live=setup(tmp_path,monkeypatch)
 with pytest.raises(ValueError):live.action(dict(action='start',client='a',opponent='unknown'))
 assert live.proc is None

def test_start_retry_after_stop_does_not_restart(tmp_path,monkeypatch):
 live=setup(tmp_path,monkeypatch);request=dict(action='start',client='a',opponent='g0',operation='once')
 live.action(request);first=live.proc;live.stop('done');live.action(request)
 assert live.proc is first and first.dead

def test_next_generation_does_not_replace_frozen_main(tmp_path,monkeypatch):
 import blokus.live_worker as w
 import blokus.g10_frozen as frozen
 import blokus.gen4 as gen
 import blokus.margin_network as net
 import blokus.choice_search as search
 from blokus.engine import legal_moves
 monkeypatch.setattr(w,'R',tmp_path);monkeypatch.setattr(gen,'load',lambda *a:(None,None))
 monkeypatch.setattr(frozen,'load',lambda *a:(None,None))
 monkeypatch.setattr(net,'NetworkEvaluator',lambda path:lambda s:0)
 class Agent:
  def __init__(self,*a,**kw):self.stats={}
  def act(self,s,rng):
   moves=legal_moves(s);return moves[0].move if moves else None
 monkeypatch.setattr(search,'ChoiceSearch',Agent)
 scans=[]
 def registry():
  g=len(scans)+1;scans.append(g)
  return dict(latest=f'g{g}',main='g10-frozen',models=[dict(id='g10-frozen',generation=10,name='fixed',sha256='fixed',path='fake',width=8,unit='points'),dict(id=f'g{g}',generation=g,name='new',sha256=str(g),path='fake',width=8,unit='points'),dict(id='g0',generation=0,name='base',sha256='0',path='fake',width=8,unit='points')])
 monkeypatch.setattr(w,'registry',registry);w.write(tmp_path/'command.json',dict(session='fixed',opponent='g0',pace=.25));w.write(tmp_path/'lease.json',dict(expires=time.time()+60))
 def pause(seconds):return len(scans)<2 or seconds!=3
 monkeypatch.setattr(time,'sleep',lambda _:None)
 # Drive exactly two games; lease revocation after the second completed publish.
 original=w.write
 def writer(path,data):
  original(path,data)
  if str(path).endswith('fixed-1.json'):original(tmp_path/'lease.json',{'expires':0})
 monkeypatch.setattr(w,'write',writer)
 # Worker pause is short-circuited via monotonic clock to avoid wall-clock sleeps.
 tick=[0]
 def monotonic():tick[0]+=4;return tick[0]
 monkeypatch.setattr(time,'monotonic',monotonic)
 w.run();first=w.read(tmp_path/'fixed-0.json');second=w.read(tmp_path/'fixed-1.json')
 assert first['models'][0]['sha256']=='fixed' and first['latest_seat']==0
 assert second['models'][1]['sha256']=='fixed' and second['latest_seat']==1
 assert first['complete'] and second['complete']
