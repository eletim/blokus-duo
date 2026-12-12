import json
from playwright.sync_api import sync_playwright
from pathlib import Path
out=Path('/home/eletim/blokus-console/artifacts/depth-ui');checks=[]
with sync_playwright() as p:
 b=p.chromium.launch(executable_path='/usr/bin/google-chrome',args=['--no-sandbox'])
 for w,h in [(390,844),(1440,900)]:
  page=b.new_page(viewport={'width':w,'height':h});errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
  page.goto('http://100.95.30.96:8766/depth');page.wait_for_function("document.querySelector('#phase').textContent.includes('実行中')")
  assert '6,144' in page.inner_text('body')
  assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
  page.locator('summary').click();assert '3784435' in page.inner_text('#data');page.locator('summary').click()
  page.screenshot(path=str(out/f'{w}-running.png'),full_page=True)
  checks.append(dict(width=w,height=h,phase=page.inner_text('#phase'),count=page.inner_text('#count'),errors=errors));assert not errors
  page.close()
 b.close()
(out/'checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2));print(checks)
