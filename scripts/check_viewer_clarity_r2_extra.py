import json
from pathlib import Path
from playwright.sync_api import sync_playwright
out=Path('artifacts/viewer-clarity-r2')
with sync_playwright() as p:
 b=p.chromium.launch(executable_path='/usr/bin/google-chrome',args=['--no-sandbox']);page=b.new_page(viewport={'width':1440,'height':900});page.goto('http://100.95.30.96:8766/viewer');page.wait_for_function('window.viewerState?.().players[0]?.loaded')
 page.locator('[data-type=evaluation] summary').click();page.locator('.virtual').check();page.locator('.komi').fill('4');page.locator('.komi').dispatch_event('change');assert '青が約3点' in page.locator('.prediction').inner_text();assert '黄が約1点' in page.locator('.hypothetical').inner_text()
 page.locator('#workspace-menu summary').click();page.locator('#add').click();page.locator('#types button').filter(has_text='自己対戦再生').click();page.wait_for_function('window.viewerState && viewerState().players.length===2 && viewerState().players.every(p=>p.loaded)');page.locator('#workspace-menu summary').click();page.locator('.step').first.click();assert page.evaluate('viewerState().players.map(p=>p.ply)')==[1,0]
 stored=page.evaluate('localStorage.getItem("blokus.panel-layout.v1")');page.reload();page.wait_for_function('window.viewerState && viewerState().players.length===2 && viewerState().players.every(p=>p.loaded)');assert stored==page.evaluate('localStorage.getItem("blokus.panel-layout.v1")')
 page.locator('[data-preset=learn]').click();page.wait_for_selector('.stage');page.wait_for_function('document.querySelector(".stage").textContent.includes("計算完了")');text=page.locator('[data-type=progress]').inner_text();assert '未取得秒' not in text and '33,000局 / 10世代' in text;page.screenshot(path=str(out/'learning.png'))
 (out/'extra.json').write_text(json.dumps({'sign_flip':'actual komi0 blue+3.34; virtual komi4 yellow0.66; board unchanged','independent_replays':True,'reload_storage':True,'completed_learning':True},ensure_ascii=False,indent=2));b.close()
