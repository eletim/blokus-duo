"""Read-only verification of distinct native-control progress and preserved results."""
import json,sys
from pathlib import Path
from playwright.sync_api import sync_playwright
out=Path('/home/eletim/blokus-cpu-nnue/artifacts/nnue-native-control-ui');out.mkdir(exist_ok=True);phase='final' if '--final' in sys.argv else 'selected' if '--selected' in sys.argv else 'progress';checks=[];assert not (out/f'{phase}-browser.json').exists()
with sync_playwright() as p:
 b=p.chromium.launch(executable_path='/usr/bin/google-chrome',args=['--no-sandbox'],headless=True)
 for w,h in [(390,844),(1440,900)]:
  page=b.new_page(viewport={'width':w,'height':h});errors=[];page.on('pageerror',lambda e:errors.append(str(e)));page.goto('http://100.95.30.96:8766/nnue');page.wait_for_function("document.querySelector('#native-control').textContent.includes('g5')")
  text=page.locator('#native-control').inner_text();assert '新規学習0局' in text and 'cap48' in text
  if phase=='final':assert '全棋譜監査完了' in text and '40.36%' in text and '50.91%' in text and '確認できません' in text and '160.43MB' in text and '未判定' not in text
  else:assert '未判定' in text
  if phase=='selected':assert '1.136' in text and 'native-map' in text and '監査完了' in page.locator('#integrated').inner_text()
  assert '1.201' in page.locator('#integrated').inner_text() and '38.80%' in page.locator('#conv-depth').inner_text()
  assert page.evaluate('document.documentElement.scrollWidth<=innerWidth');page.screenshot(path=str(out/f'{phase}-{w}.png'),full_page=True);page.screenshot(path=str(out/f'{phase}-viewport-{w}.png'))
  page.locator('details summary').click();assert 'native_control' in page.locator('#raw').inner_text();page.locator('details summary').click();page.goto('http://100.95.30.96:8766/viewer');page.locator('#workspace-menu summary').click();page.locator('a[href="/nnue"]').click();page.wait_for_url('**/nnue');assert not errors;checks.append(dict(viewport=[w,h],errors=errors,old_results=True,details=True,viewer_link=True));page.close()
 b.close()
(out/f'{phase}-browser.json').write_text(json.dumps(checks,indent=2));print(checks)
