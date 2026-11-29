import asyncio,json
from pathlib import Path
from playwright.async_api import async_playwright
async def run():
 out=Path('artifacts/komi4-choice/browser');out.mkdir(exist_ok=True)
 async with async_playwright() as pw:
  b=await pw.chromium.launch(executable_path='/usr/bin/google-chrome',headless=True,args=['--no-sandbox'])
  p=await b.new_page(viewport={'width':1440,'height':1000});errors=[];p.on('pageerror',lambda e:errors.append(str(e)))
  await p.goto('http://100.95.30.96:8766/viewer')
  await p.evaluate("localStorage.setItem('blokus.panel-layout.v1',JSON.stringify({version:1,panels:[]}))")
  await p.reload();await p.locator('#add').click();await p.get_by_role('button',name='手選択比較 · 10×10').click()
  panel=p.locator('[data-type=choice]');await panel.locator('tbody.rows tr').first.wait_for()
  count=await panel.locator('tbody.rows tr').count();assert count==9
  assert await panel.locator('.prediction-rows tr').count()==3
  await panel.locator('.opponent').select_option('prior');assert await panel.locator('tbody.rows tr').count()==count
  await panel.locator('.phase').select_option('results');assert await panel.locator('tbody.rows tr').count()==6
  assert '独立最終評価' in await panel.locator('.choice-state').inner_text()
  assert 'diagnostic' in await panel.locator('.details').text_content()
  await panel.locator('.opponent').select_option('gen4')
  assert '57.81%' in await panel.locator('tbody.rows').inner_text()
  await p.screenshot(path=str(out/'choice-final.png'),full_page=True)
  await panel.locator('.phase').select_option('validation-summary');await p.reload();await panel.locator('tbody.rows tr').first.wait_for()
  await p.screenshot(path=str(out/'choice-desktop.png'),full_page=True)
  saved=await p.evaluate("localStorage.getItem('blokus.panel-layout.v1')")
  await p.set_viewport_size({'width':390,'height':844});await p.screenshot(path=str(out/'choice-mobile.png'),full_page=True)
  assert await p.evaluate('document.documentElement.scrollWidth<=innerWidth')
  assert saved==await p.evaluate("localStorage.getItem('blokus.panel-layout.v1')")
  assert not errors,errors
  (out/'check.json').write_text(json.dumps({'complete_validation_configs':count,'complete_final_configs':6,'phase_switch':True,'opponent_switch':True,'restore':True,'mobile':True,'errors':errors}))
  print('PASS',count,'completed configurations');await b.close()
asyncio.run(run())
