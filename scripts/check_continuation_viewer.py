import json
from pathlib import Path
from playwright.sync_api import sync_playwright
out=Path('artifacts/width8-next-ui');out.mkdir(exist_ok=True)
layout=dict(version=1,panels=[dict(id='replay-1',type='replay',x=0,y=0,w=10,h=15),dict(id='evaluation-1',type='evaluation',x=10,y=0,w=10,h=8)])
checks=[]
with sync_playwright() as p:
 b=p.chromium.launch(executable_path='/usr/bin/google-chrome',args=['--no-sandbox'])
 for width,height in [(390,844),(1440,900)]:
  for saved in [False,True]:
   c=b.new_context(viewport=dict(width=width,height=height))
   if saved:c.add_init_script('localStorage.setItem("blokus.panel-layout.v1",'+json.dumps(json.dumps(layout))+')')
   page=c.new_page();errors=[];page.on('pageerror',lambda e:errors.append(str(e)));page.goto('http://100.95.30.96:8766/viewer');page.wait_for_selector('.board');page.wait_for_timeout(1000)
   if saved:
    page.wait_for_function('viewerState().players[0]?.loaded');assert not page.locator('.actual').is_visible();page.locator('.step').click();assert page.locator('.last-piece').count()>0
   initial=page.locator('.board').first.bounding_box();assert initial['y']+initial['height']<=height,initial
   page.screenshot(path=str(out/(f'{width}-'+('saved' if saved else 'new')+'.png')))
   before=page.evaluate('localStorage.getItem("blokus.panel-layout.v1")');page.locator('[data-preset=additional]').click();page.wait_for_function('document.querySelector("[data-type=additional] .stage")?.textContent.includes("g10")');page.wait_for_function('!document.querySelector("[data-type=teacher] .state")?.textContent.includes("取得中")');
   text=page.locator('[data-type=additional]').inner_text();assert '66,000' in text and 'ブラウザを閉じても学習は続きます' in text
   box=page.locator('[data-type=teacher] .board').bounding_box();assert box is None or box['y']+box['height']<=height,box
   assert page.evaluate('localStorage.getItem("blokus.panel-layout.v1")')==before
   page.screenshot(path=str(out/(f'{width}-additional-'+('saved' if saved else 'new')+'.png')))
   page.locator('#workspace-menu summary').click();page.locator('#own').click();page.locator('#workspace-menu summary').click()
   if saved:assert page.evaluate('viewerState().layout')==layout
   assert not errors,errors
   checks.append(dict(width=width,saved=saved,initial=initial,additional_board=box,progress=text,errors=errors));c.close()
 b.close()
(out/'checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2));print(json.dumps(checks,ensure_ascii=False))
