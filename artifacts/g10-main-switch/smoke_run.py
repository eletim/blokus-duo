import json,time,urllib.request,sqlite3,math,pathlib
url='http://127.0.0.1:8767'
def req(path,data=None):
 return json.load(urllib.request.urlopen(urllib.request.Request(url+path,data=json.dumps(data).encode() if data is not None else None,headers={'Content-Type':'application/json'})))
reports=[]
for seat in [0,1]:
 g=req('/api/new',dict(seat=seat,mode='g10-frozen',budget=500));key=g['id'];deadline=time.time()+180
 while not g['done']:
  assert time.time()<deadline
  assert not g['error'],g['error']
  if not g['busy'] and g['turn']==seat and g['legal']:
   # Fixed deterministic legal first move; no additional AI evaluation for the human side.
   g=req('/api/move',dict(id=key,revision=g['revision'],move=g['legal'][0]))
  else:time.sleep(.03);g=req('/api/game/'+key)
 assert g['komi']==4 and g['adjusted_scores']==[g['scores'][0],g['scores'][1]+4]
 assert g['model_sha256']=='87901e2564006ca70548006f628426afda11f134be4a38d0369961cd61207d7b'
 reports.append(dict(id=key,seat=seat,plies=g['revision'],scores=g['scores'],adjusted=g['adjusted_scores'],hash=g['model_sha256'],passes=sum(m is None for m in g['history'])))
pathlib.Path('/home/eletim/blokus-console/artifacts/g10-main-switch/smoke-games.json').write_text(json.dumps(reports,indent=2));print(reports)
