import asyncio,json,urllib.request
from pathlib import Path
from playwright.async_api import async_playwright
async def run():
 out=Path('artifacts/komi4-choice/browser');out.mkdir(exist_ok=True)
 async with async_playwright() as pw:
  b=await pw.chromium.launch(executable_path='/usr/bin/google-chrome',headless=True,args=['--no-sandbox'])
  p=await b.new_page(viewport={'width':1440,'height':1000});errors=[];p.on('pageerror',lambda e:errors.append(str(e)))
  await p.goto('http://100.95.30.96:8766/viewer');await p.wait_for_function('window.viewerState && viewerState().players.every(p=>p.loaded)')
  r=p.locator('[data-type=replay]');await r.locator('.group').select_option('choice:validation-match-dual100-w4')
  await p.wait_for_function("viewerState().players[0].loaded && document.querySelector('[data-type=replay] .players').textContent.includes('dual100')")
  await r.locator('.seek').fill('8');await r.locator('.seek').dispatch_event('input')
  await p.wait_for_function("document.querySelector('[data-type=evaluation] .prediction').textContent.includes('候補モデル dual100')")
  assert '未校正' in await p.locator('[data-type=evaluation] .meaning').inner_text()
  assert '相手手番も同じ候補モデル' in await p.locator('[data-type=evaluation] .prediction').inner_text()
  await r.locator('.step').click();await r.locator('.back').click()
  await r.locator('.speed').select_option('100');await r.locator('.play').click();await p.wait_for_timeout(350);await r.locator('.play').click()
  await p.screenshot(path=str(out/'choice-replay.png'),full_page=True)
  assert not errors,errors
  (out/'replay-check.json').write_text(json.dumps({'choice_replay':True,'uncalibrated_label':True,'candidate_prediction_provenance':True,'controls':True,'errors':errors}))
  print('PASS choice replay and evaluation provenance');await b.close()
asyncio.run(run())
