"""Read-only VPN page check at mobile/desktop sizes; no live-match controls."""
import json,sys
from pathlib import Path
from playwright.sync_api import sync_playwright
out=Path('/home/eletim/blokus-cpu-nnue/artifacts/nnue-integrated-ui');out.mkdir(exist_ok=True)
phase='final' if '--final' in sys.argv else 'progress';checks=[]
assert not (out/f'{phase}-browser-check.json').exists()
with sync_playwright() as p:
 b=p.chromium.launch(executable_path='/usr/bin/google-chrome',args=['--no-sandbox'],headless=True)
 for w,h in [(390,844),(1440,900)]:
  page=b.new_page(viewport={'width':w,'height':h});errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
  page.goto('http://100.95.30.96:8766/nnue');page.wait_for_function("document.querySelector('#integrated').textContent.includes('1.201')")
  text=page.locator('#integrated').inner_text();assert '972' in text and 'cap48' in text and 'g5' in text
  if phase=='final':assert '監査完了' in text and '未判定' not in text and 'previous-conv' in text
  else:assert '未判定' in text
  assert '38.80%' in page.locator('#conv-depth').inner_text()
  page.screenshot(path=str(out/f'{phase}-{w}.png'),full_page=True)
  page.screenshot(path=str(out/f'{phase}-viewport-{w}.png'))
  page.locator('details summary').click();assert 'integrated' in page.locator('#raw').inner_text();page.locator('details summary').click()
  assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
  page.goto('http://100.95.30.96:8766/viewer');page.locator('#workspace-menu summary').click();page.locator('a[href="/nnue"]').click();page.wait_for_url('**/nnue')
  assert not errors;checks.append({'viewport':[w,h],'stage':phase,'old_results_preserved':True,'details':True,'viewer_link':True,'errors':errors});page.close()
 b.close()
(out/f'{phase}-browser-check.json').write_text(json.dumps(checks,indent=2));print(checks)
