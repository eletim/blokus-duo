import json
from pathlib import Path
from playwright.sync_api import sync_playwright
out=Path('artifacts/width8-next-ui');checks=[]
with sync_playwright() as p:
 b=p.chromium.launch(executable_path='/usr/bin/google-chrome',args=['--no-sandbox'])
 for width,height in [(390,844),(1440,900)]:
  c=b.new_context(viewport=dict(width=width,height=height));page=c.new_page();errors=[];page.on('pageerror',lambda e:errors.append(str(e)));page.goto('http://100.95.30.96:8766/viewer?view=additional');page.wait_for_function('window.viewerState?.().players[0]?.loaded',timeout=60000)
  panel=page.locator('[data-type=teacher]');assert '学習候補・採否未確定' in panel.inner_text();assert not panel.locator('.result').is_visible();assert '後手に 4点' in panel.inner_text();box=panel.locator('.board').bounding_box();assert box['y']+box['height']<=height,box
  page.screenshot(path=str(out/f'{width}-teacher-g11.png'));panel.locator('.step').click();assert panel.locator('.last-piece').count()>0
  panel.locator('.seek').evaluate('(e)=>{e.value=e.max;e.dispatchEvent(new Event("input",{bubbles:true}))}');assert panel.locator('.result').is_visible();result=panel.locator('.result').inner_text();panel.locator('.play').click();page.wait_for_timeout(1800);assert panel.locator('.result').is_visible();page.wait_for_function('!document.querySelector("[data-type=teacher] .result").hidden === false',timeout=10000)
  assert not errors,errors;checks.append(dict(width=width,board=box,result=result,errors=errors,terminal_hold=True));c.close()
 b.close()
(out/'teacher-checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2));print(checks)
