import json,time,pathlib
from playwright.sync_api import sync_playwright
root=pathlib.Path('/home/eletim/blokus-console');out=root/'artifacts/g10-main-switch/ui';out.mkdir(exist_ok=True)
token=dict(x.split(b'=',1) for x in pathlib.Path('/proc/3832373/environ').read_bytes().split(b'\0') if b'=' in x)[b'BLOKUS_TEST_TOKEN'].decode()
report={'errors':[]};base='http://100.95.30.96'
with sync_playwright() as p:
 b=p.chromium.launch(executable_path='/usr/bin/google-chrome',args=['--no-sandbox'])
 c=b.new_context(viewport={'width':1440,'height':900},extra_http_headers={'X-Blokus-Test-Token':token});page=c.new_page();page.on('pageerror',lambda e:report['errors'].append(str(e)))
 page.goto(base+':8765/');page.wait_for_function('typeof game!=="undefined" && game && game.legal.length>0')
 g=page.evaluate('game');assert g['mode']=='g10-frozen' and g['budget']==500 and g['komi']==4 and g['archive']['kind']=='test';key=g['id'];report['production_game']=key
 assert page.locator('#mode').input_value()=='g10-frozen';assert page.locator('#budget').input_value()=='500'
 for width,height in [(1440,900),(390,844)]:
  page.set_viewport_size({'width':width,'height':height});page.screenshot(path=str(out/f'{width}-new.png'),full_page=True)
 # Choose a legal human placement, then click the actual confirmation button.
 page.evaluate('()=>{[piece,orientation,...anchor]=game.legal[0];render()}');page.locator('#place').click();page.wait_for_function('game.revision>=2 && !game.busy')
 page.evaluate('''async()=>{const deadline=Date.now()+180000;while(!game.done){if(Date.now()>deadline)throw Error('deadline');if(!game.busy&&game.turn===game.seat&&game.legal.length){game=await api('/api/move',{id:game.id,revision:game.revision,move:game.legal[0]});}else{await new Promise(r=>setTimeout(r,70));game=await api('/api/game/'+game.id);}if(game.error)throw Error(game.error);}render();}''')
 g=page.evaluate('game');assert g['done'] and g['adjusted_scores'][1]==g['scores'][1]+4
 assert any(s and s.get('unit')=='points' and s.get('root_scores') for s in g['move_stats']);report['finished']=g
 for width,height in [(390,844),(1440,900)]:
  page.set_viewport_size({'width':width,'height':height});page.screenshot(path=str(out/f'{width}-finished.png'),full_page=True)
 # Real saved test record, explicit test URL; normal human history keeps excluding tests.
 rp=c.new_page();rp.on('pageerror',lambda e:report['errors'].append(str(e)));rp.goto(base+':8766/viewer?replay='+key+'&test=1');rp.wait_for_function('window.viewerState?.().players.some(p=>p.loaded)');rp.locator('.seek').first.fill(str(g['revision']));rp.locator('.seek').first.dispatch_event('input')
 data=rp.request.get(base+':8766/api/archive?id='+key+'&test=1').json();assert data['komi']==4 and data['model_sha256']==g['model_sha256'];assert data['frames'][-1]['done'];assert data['kind']=='検証対局';report['replay']={'plies':len(data['moves']),'hash':data['model_sha256'],'komi':data['komi']}
 for width,height in [(390,844),(1440,900)]:
  rp.set_viewport_size({'width':width,'height':height});rp.screenshot(path=str(out/f'{width}-replay.png'),full_page=True)
 lp=c.new_page();lp.on('pageerror',lambda e:report['errors'].append(str(e)));lp.goto(base+':8766/viewer');lp.locator('.start').wait_for();lp.wait_for_function('!document.querySelector(".start").disabled',timeout=60000);lp.locator('.opponent').select_option('gen4');lp.locator('.start').click()
 deadline=time.time()+60
 while True:
  live=lp.request.get(base+':8766/api/live').json()
  if live.get('game') and len(live['game']['moves'])>=3:break
  assert time.time()<deadline,live
  lp.wait_for_timeout(500)
 assert live['registry']['main']=='g10-frozen' and live['registry']['latest']=='g20';assert live['game']['models'][0]['id']=='g10-frozen';assert live['game']['models'][0]['sha256']==g['model_sha256'];assert live['game']['budget_ms']==500;report['live']=live
 for width,height in [(1440,900),(390,844)]:
  lp.set_viewport_size({'width':width,'height':height});lp.screenshot(path=str(out/f'{width}-live.png'),full_page=True)
 lp.locator('.stop').click();lp.wait_for_function('document.querySelector(".start").disabled===false');report['stopped']=lp.request.get(base+':8766/api/live').json()['active']==False
 assert not report['errors'];(out/'checks.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));b.close()
print('production UI/new/full game/saved replay/live verified')
