import asyncio,json
from pathlib import Path
from playwright.async_api import async_playwright
async def run():
 out=Path('artifacts/komi4-width8/browser');out.mkdir(exist_ok=True)
 async with async_playwright() as pw:
  b=await pw.chromium.launch(executable_path='/usr/bin/google-chrome',headless=True,args=['--no-sandbox'])
  p=await b.new_page(viewport={'width':1440,'height':1000});errors=[];p.on('pageerror',lambda e:errors.append(str(e)))
  await p.goto('http://100.95.30.96:8766/viewer')
  api=await(await p.request.get('http://100.95.30.96:8766/api/width8')).json();assert api['plan']['additional_unique_train_target']==33000
  await p.evaluate("localStorage.setItem('blokus.panel-layout.v1',JSON.stringify({version:1,panels:[]}))");await p.reload()
  for name in ['幅8追加学習 · 10×12','学習進捗 · 10×8']:
   await p.locator('#add').click();await p.get_by_role('button',name=name).click()
  curve=p.locator('[data-type=width8]');progress=p.locator('[data-type=progress]')
  await curve.locator('.chart').wait_for();await progress.locator('.learning').wait_for()
  assert '新規一意教師' in await progress.inner_text()
  assert '幅8' in await curve.locator('.meta').inner_text()
  assert await curve.locator('.rows tr').count()==len(api['benchmarks'])
  await curve.locator('.metric').select_option('point_rate');await curve.locator('.seat').select_option('1');await curve.locator('.opponent').select_option('prior')
  await p.screenshot(path=str(out/'desktop.png'),full_page=True)
  saved=await p.evaluate("localStorage.getItem('blokus.panel-layout.v1')");await p.reload();await progress.locator('.learning').wait_for()
  assert await p.locator('[data-type=width8]').count()==1
  await p.set_viewport_size({'width':390,'height':844});await p.screenshot(path=str(out/'mobile.png'),full_page=True)
  assert await p.evaluate('document.documentElement.scrollWidth<=innerWidth')
  assert saved==await p.evaluate("localStorage.getItem('blokus.panel-layout.v1')")
  assert not errors,errors
  (out/'check.json').write_text(json.dumps(dict(benchmark_points=len(api['benchmarks']),stage=api['status'],progress_new_run=True,metric_seat_opponent=True,restore=True,mobile=True,errors=errors),indent=2))
  print('PASS width8 live progress, completed-only curve, restore and390px');await b.close()
asyncio.run(run())
