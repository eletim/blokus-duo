import json
from pathlib import Path
from playwright.sync_api import sync_playwright
out=Path('/home/eletim/blokus-console/artifacts/viewer-clarity-r2');out.mkdir(exist_ok=True)
checks={}
with sync_playwright() as p:
 b=p.chromium.launch(executable_path='/usr/bin/google-chrome',args=['--no-sandbox'])
 for w,h in [(390,844),(1440,900)]:
  for saved in [False,True]:
   c=b.new_context(viewport={'width':w,'height':h});page=c.new_page();errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
   if saved:c.add_init_script('localStorage.setItem("blokus.panel-layout.v1",JSON.stringify({version:1,panels:[{id:"replay-1",type:"replay",x:0,y:0,w:10,h:15},{id:"evaluation-2",type:"evaluation",x:10,y:0,w:10,h:8}]}))')
   page.goto('http://100.95.30.96:8766/viewer');page.wait_for_function('window.viewerState?.().players[0]?.loaded');page.wait_for_timeout(200)
   box=page.locator('.board').bounding_box();assert box['y']+box['height']<=h,box
   key=f'{w}-'+('saved' if saved else 'new');checks[key]={'board':box,'errors':errors};page.screenshot(path=str(out/(key+'.png')))
   assert not page.locator('.actual').is_visible()
   assert page.locator('.prediction').inner_text()==page.locator('.advantage').inner_text()
   page.locator('.step').click();assert page.locator('.last-piece').count()>0
   page.locator('[data-type=evaluation] details summary').click();page.locator('.virtual').check();page.locator('.komi').fill('30');page.locator('.komi').dispatch_event('change');assert '仮想再採点' in page.locator('.hypothetical').inner_text();assert page.locator('.prediction').inner_text()==page.locator('.advantage').inner_text()
   page.locator('.reveal').check();assert page.locator('.actual').is_visible();page.locator('.reveal').uncheck();assert not page.locator('.actual').is_visible()
   page.locator('.seek').evaluate('(e)=>{e.value=e.max;e.dispatchEvent(new Event("input"))}');assert page.locator('.actual').is_visible();page.locator('.play').click();page.wait_for_timeout(2100);assert page.locator('.result').is_visible();page.wait_for_timeout(1400);page.wait_for_function('window.viewerState().players[0].index===1');page.locator('.play').click()
   original=page.evaluate('localStorage.getItem("blokus.panel-layout.v1")')
   for mode in ['compare','learn','watch']:
    page.locator(f'[data-preset={mode}]').click();page.wait_for_timeout(600);assert page.evaluate('localStorage.getItem("blokus.panel-layout.v1")')==original
   page.wait_for_function('window.viewerState().players[0]?.loaded');box=page.locator('.board').bounding_box();assert box['y']+box['height']<=h,box
   page.locator('#workspace-menu summary').click();page.locator('#own').click();page.locator('#workspace-menu summary').click()
   checks[key]['passed']=['prediction consistency','hidden result / opt in','terminal 3sec','presets preserve storage','last piece'];c.close()
 b.close()
(out/'checks.json').write_text(json.dumps(checks,indent=2));print(json.dumps(checks,indent=2))
