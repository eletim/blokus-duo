import json
from pathlib import Path
from playwright.sync_api import sync_playwright
out=Path('/home/eletim/blokus-console/artifacts/depth-ui');checks=[]
with sync_playwright() as p:
 b=p.chromium.launch(executable_path='/usr/bin/google-chrome',args=['--no-sandbox'])
 for w,h in [(390,844),(1440,900)]:
  page=b.new_page(viewport={'width':w,'height':h});errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
  page.goto('http://100.95.30.96:8766/depth');page.wait_for_function("document.querySelector('#phase').textContent.includes('監査完了') && document.querySelector('#board').children.length===196")
  assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
  assert page.locator('#scores tbody tr').count()==4
  assert page.locator('#game-result').is_hidden()
  assert page.locator('#board span[style*="rgb(83, 166, 229)"]').count()>0
  page.locator('#next').click();assert page.locator('#board span').evaluate_all("els=>els.filter(e=>e.style.outlineStyle==='solid').length")>0
  page.locator('#end').click();assert page.locator('#game-result').is_visible()
  page.locator('#before').click();page.wait_for_timeout(300);assert page.locator('#game-result').is_hidden()
  page.locator('#opponent').select_option('g10');assert page.locator('#scores tbody tr').count()==4
  page.locator('#opponent').select_option('gen4')
  page.screenshot(path=str(out/f'{w}-final.png'),full_page=True)
  page.locator('#board').screenshot(path=str(out/f'{w}-example-board.png'))
  checks.append(dict(width=w,height=h,phase=page.inner_text('#phase'),count=page.inner_text('#count'),table=page.inner_text('#scores'),examples=page.locator('#examples option').count(),errors=errors));assert not errors
  page.close()
 b.close()
(out/'final-checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2));print(checks)
