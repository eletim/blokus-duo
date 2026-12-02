"""Real-browser regression: grid constraints and independent replay lifecycles."""
import asyncio,json,time
from pathlib import Path
from playwright.async_api import async_playwright
OUT=Path('artifacts/viewer-clarity/regression');OUT.mkdir(exist_ok=True,parents=True)
async def run():
 async with async_playwright() as pw:
  browser=await pw.chromium.launch(executable_path='/usr/bin/google-chrome',headless=True,args=['--no-sandbox'])
  page=await browser.new_page(viewport={'width':1440,'height':1100});errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
  async def state():return await page.evaluate('viewerState()')
  async def ready():await page.wait_for_function('window.viewerState && viewerState().players.length && viewerState().players.every(p=>p.loaded)',timeout=120000)
  async def geometry(id):return next(p for p in (await state())['layout']['panels'] if p['id']==id)
  async def numeric(id,**kw):
   n=page.locator(f'[data-id="{id}"]')
   for k,v in kw.items():await n.locator(f'input[name={k}]').fill(str(v))
   await n.get_by_role('button',name='適用',exact=True).click()
  await page.add_init_script("""if(!sessionStorage.getItem('legacy-fixture')){localStorage.setItem('blokus.panel-layout.v1',JSON.stringify({"version": 1, "panels": [{"id": "replay-1", "type": "replay", "x": 0, "y": 0, "w": 10, "h": 15}, {"id": "evaluation-1", "type": "evaluation", "x": 10, "y": 0, "w": 10, "h": 8}, {"id": "trend-1", "type": "trend", "x": 10, "y": 8, "w": 10, "h": 12}, {"id": "progress-1", "type": "progress", "x": 0, "y": 15, "w": 10, "h": 8}, {"id": "analysis-1", "type": "analysis", "x": 0, "y": 23, "w": 10, "h": 7}]}));sessionStorage.setItem('legacy-fixture','1')}""")
  await page.goto('http://100.95.30.96:8766/viewer');await ready()
  await page.wait_for_selector('[data-type=trend] tbody tr',timeout=180000)
  assert await page.locator('[data-type=trend] tbody tr').count()==11
  await page.screenshot(path=str(OUT/'desktop.png'),full_page=True)
  # Switch actual data panels.
  await page.locator('[data-type=trend] .opponent').select_option('prior');await page.locator('[data-type=trend] .metric').select_option('point_rate');await page.locator('[data-type=trend] .seat').select_option('1')
  await page.locator('[data-type=analysis] .komi').select_option('4')
  await page.locator('#edit').click()
  # Numeric safe rejection and valid size.
  original=await geometry('replay-1');await numeric('replay-1',x=20);assert await geometry('replay-1')==original
  await numeric('replay-1',w=11);assert await geometry('replay-1')==original
  await numeric('replay-1',w=5);assert await geometry('replay-1')==original
  await numeric('replay-1',w=8,h=13);assert (await geometry('replay-1'))['w']==8
  # Real pointer drag one grid cell, then corner resize.
  h=page.locator('[data-id=replay-1] .handle');await h.scroll_into_view_if_needed();box=await h.bounding_box();cw=(await page.locator('#desk').bounding_box())['width']/20
  await page.mouse.move(box['x']+30,box['y']+15);await page.mouse.down();await page.mouse.move(box['x']+30+cw,box['y']+75,steps=8);await page.mouse.up()
  assert (await geometry('replay-1'))['x']==1 and (await geometry('replay-1'))['y']==1
  corner=page.locator('[data-id=replay-1] .resize.se');await corner.scroll_into_view_if_needed();b=await corner.bounding_box();await page.mouse.move(b['x']+10,b['y']+10);await page.mouse.down();await page.mouse.move(b['x']+10-cw,b['y']+10-60,steps=8);await page.mouse.up();assert (await geometry('replay-1'))['w']==7
  # Keyboard move and resize.
  await h.focus();await h.press('ArrowLeft');await h.press('Shift+ArrowRight');assert (await geometry('replay-1'))['x']==0 and (await geometry('replay-1'))['w']==8
  # Free room for a second full replay; all timers independent.
  await page.locator('[data-id=trend-1] .remove').click();await page.locator('[data-id=evaluation-1] .remove').click()
  await page.locator('#add').click();await page.locator('#types button').filter(has_text='自己対戦再生').click();await ready()
  players=(await state())['players'];second=players[1]['id'];assert len(players)==2
  a=page.locator('[data-id=replay-1]');b=page.locator(f'[data-id="{second}"]')
  await a.locator('.speed').select_option('100');await a.locator('.play').click();await page.wait_for_timeout(450);await a.locator('.play').click();assert (await state())['players'][0]['ply']>0 and (await state())['players'][1]['ply']==0
  await b.locator('.step').click();assert (await state())['players'][1]['ply']==1
  await b.locator('.back').click();assert (await state())['players'][1]['ply']==0
  # New evaluation panel references chosen independent replay.
  await page.locator('#add').click();await page.locator('#types button').filter(has_text='AI評価').click()
  ev=page.locator('[data-type=evaluation]');await ev.locator('.source').select_option(second);await b.locator('.step').click();assert '1手' in await ev.locator('.reference').inner_text()
  await ev.locator('summary').click()
  await ev.locator('.perspective').select_option('0');await ev.locator('.komi').fill('6');await ev.locator('.komi').dispatch_event('change')
  # Seek terminal and verify three seconds remains even after speed change.
  await b.locator('.seek').evaluate('(e)=>{e.value=e.max;e.dispatchEvent(new Event("input"))}')
  assert await b.locator('.result').is_visible();await b.locator('.play').click();t=time.monotonic();await page.wait_for_timeout(1200);await b.locator('.speed').select_option('100');await page.wait_for_timeout(1100);assert (await state())['players'][1]['index']==0
  await page.wait_for_function('viewerState().players[1].index===1',timeout=3000);assert time.monotonic()-t>=2.8
  await b.locator('.play').click()
  # Delete active replay, no stale reference, no continuing timers.
  await b.locator('.play').click();await b.locator('.remove').click();assert len((await state())['players'])==1
  assert '参照元なし' in await ev.locator('.reference').inner_text()
  saved=(await state())['layout'];await page.reload();await ready();assert (await state())['layout']==saved
  await page.screenshot(path=str(OUT/'edited.png'),full_page=True)
  # Mobile layout must not mutate PC storage. Touch actual pointer path separately.
  await page.set_viewport_size({'width':390,'height':844});await page.wait_for_timeout(200)
  assert await page.evaluate('document.documentElement.scrollWidth<=390')
  assert (await state())['layout']==saved
  board=await page.locator('[data-type=replay] .board').bounding_box();assert abs(board['width']-board['height'])<1
  await page.screenshot(path=str(OUT/'mobile.png'),full_page=True)
  await page.reload();await ready();assert (await state())['layout']==saved
  # Corrupt and unknown-version persistence recovers.
  for bad in ['{"version":9,"panels":[]}','{"version":1,"panels":[{"id":"x","type":"replay","x":-1,"y":0,"w":10,"h":15}]}','not json']:
   await page.evaluate('(s)=>localStorage.setItem("blokus.panel-layout.v1",s)',bad);await page.reload();await ready();assert len((await state())['layout']['panels'])==2;assert '回復' in await page.locator('#notice').inner_text()
  page.on('dialog',lambda d:d.accept());await page.locator('#reset').click();await ready();assert len((await state())['layout']['panels'])==2
  assert not errors,errors
  (OUT/'browser.json').write_text(json.dumps({'passed':True,'checks':['real drag','corner resize','keyboard move/resize','numeric','boundary','overlap','minimum','add/delete','persistence','invalid version/value recovery','independent playback','seek/step/back','terminal 3 seconds and speed change','evaluation source cleanup','11-point live trend','komi','390px square board','mobile preserves desktop','reset'],'console_errors':errors},ensure_ascii=False,indent=2))
  await browser.close()
asyncio.run(run())
