import json
from pathlib import Path
from playwright.sync_api import sync_playwright
out=Path('artifacts/viewer-live-review')
layout=dict(version=1,panels=[dict(id='replay-1',type='replay',x=0,y=0,w=10,h=15),dict(id='evaluation-1',type='evaluation',x=10,y=0,w=10,h=8)])
with sync_playwright() as p:
 b=p.chromium.launch(executable_path='/usr/bin/google-chrome',args=['--no-sandbox']);checks=[]
 for width,height in [(390,844),(1440,900)]:
  c=b.new_context(viewport=dict(width=width,height=height));c.add_init_script('localStorage.setItem("blokus.panel-layout.v1",'+json.dumps(json.dumps(layout))+')');page=c.new_page();page.goto('http://100.95.30.96:8766/viewer');page.wait_for_function('window.viewerState?.().players[0]?.loaded');assert page.locator('[data-type=live]').count()==0;assert not page.locator('.actual').is_visible();assert page.locator('.advantage').inner_text()==page.locator('.prediction').inner_text();box=page.locator('.board').bounding_box();assert box['y']+box['height']<=height;page.screenshot(path=str(out/f'saved-{width}.png'));page.locator('.step').click();assert page.locator('.last-piece').count()>0
  page.locator('[data-preset=live]').click();page.wait_for_selector('.start');assert json.loads(page.evaluate('localStorage.getItem("blokus.panel-layout.v1")'))==layout
  page.locator('#workspace-menu summary').click();page.locator('#own').click();page.locator('#workspace-menu summary').click();page.wait_for_function('viewerState().players[0]?.loaded');assert page.evaluate('viewerState().layout')==layout;checks.append(dict(viewport=width,board=box,saved_preserved=True));c.close()
 c=b.new_context();page=c.new_page()
 def stale(route):
  response=route.fetch();d=response.json();d['status']={'stage':'generation-2','at':1,'completed':10,'total':3300};d['process_observation']={'active':'unknown','at':1};route.fulfill(json=d)
 page.route('**/api/width8',stale);page.goto('http://100.95.30.96:8766/viewer');page.wait_for_function('document.querySelector(".stage")?.textContent.includes("不明")');assert '学習プロセス：不明' in page.locator('.learning').inner_text();checks.append(dict(stale_unknown=True));b.close();(out/'saved-regression.json').write_text(json.dumps(checks,indent=2))
