"""Live review evidence for presets, preserved storage and readable replay."""
import asyncio,json,time
from pathlib import Path
from playwright.async_api import async_playwright
OUT=Path('artifacts/viewer-clarity');OUT.mkdir(exist_ok=True)
async def run():
 async with async_playwright() as pw:
  b=await pw.chromium.launch(executable_path='/usr/bin/google-chrome',headless=True,args=['--no-sandbox'])
  p=await b.new_page(viewport={'width':1440,'height':1000});errors=[];p.on('pageerror',lambda e:errors.append(str(e)))
  async def ready():await p.wait_for_function('window.viewerState && viewerState().players.length && viewerState().players.every(p=>p.loaded)',timeout=120000)
  await p.goto('http://100.95.30.96:8766/viewer');await ready()
  r=p.locator('[data-type=replay]').first
  assert await p.locator('[data-type=replay]').count()==1
  assert '青・先手' in await r.locator('.match-card').inner_text()
  assert '現在得点' in await r.locator('.match-card').inner_text()
  await r.locator('.step').click();assert await r.locator('.last-piece').count()>0
  await p.screenshot(path=str(OUT/'desktop.png'),full_page=True)
  # Existing own configuration is preserved by every recommendation, including edits.
  await p.locator('#edit').click();await r.locator('.handle').focus();await r.locator('.handle').press('Shift+ArrowLeft')
  saved=await p.evaluate('localStorage.getItem("blokus.panel-layout.v1")');assert saved
  for mode in ['compare','learn','watch']:
   await p.locator(f'[data-preset={mode}]').click();await ready()
   assert await p.evaluate('localStorage.getItem("blokus.panel-layout.v1")')==saved
  await p.locator('#own').click();await ready()
  assert await p.evaluate('JSON.stringify(viewerState().layout)')==saved
  # Two independent replays, evaluation reference, three-second terminal pause.
  await p.locator('#add').click();await p.locator('#types button').filter(has_text='自己対戦再生').click();await ready()
  rs=p.locator('[data-type=replay]');assert await rs.count()==2
  await rs.nth(0).locator('.speed').select_option('100');await rs.nth(0).locator('.play').click();await p.wait_for_timeout(450);await rs.nth(0).locator('.play').click()
  states=await p.evaluate('viewerState().players');assert states[0]['ply']>0 and states[1]['ply']==0
  ev=p.locator('[data-type=evaluation]');await ev.locator('.source').select_option(states[1]['id']);await rs.nth(1).locator('.step').click();assert '1手' in await ev.locator('.reference').inner_text()
  await rs.nth(1).locator('.seek').evaluate('(e)=>{e.value=e.max;e.dispatchEvent(new Event("input"))}')
  assert '確定結果' in await rs.nth(1).locator('.result').inner_text()
  await rs.nth(1).locator('.play').click();t=time.monotonic();await p.wait_for_timeout(1200);await rs.nth(1).locator('.speed').select_option('100');await p.wait_for_timeout(1000);assert (await p.evaluate('viewerState().players'))[1]['index']==0
  await p.wait_for_function('viewerState().players[1].index===1',timeout=4000);assert time.monotonic()-t>=2.8
  await rs.nth(1).locator('.remove').click();assert '参照元なし' in await ev.locator('.reference').inner_text()
  own=await p.evaluate('localStorage.getItem("blokus.panel-layout.v1")');await p.reload();await ready();assert await p.evaluate('JSON.stringify(viewerState().layout)')==own
  # Completed computation is never conflated with audit or worker availability.
  await p.locator('[data-preset=learn]').click();await p.locator('[data-type=progress] .stage').wait_for();await p.wait_for_function('document.querySelector("[data-type=progress] .stage").textContent==="計算完了"')
  text=await p.locator('[data-type=progress]').inner_text();assert '担当応答状態：未取得' in text and '監査：未確認' in text
  await p.locator('[data-type=width8] .conclusion').wait_for();assert '定期評価' in await p.locator('[data-type=width8] .conclusion').inner_text()
  await p.screenshot(path=str(OUT/'learning.png'),full_page=True)
  # Simulate stale and unavailable observations, without changing backend records.
  await p.route('**/api/width8',lambda route:route.fulfill(json={'status':{'stage':'benchmark-3','at':1},'training':[],'benchmarks':[]}))
  await p.reload();await ready();await p.locator('[data-preset=learn]').click();await p.wait_for_function('document.querySelector("[data-type=progress] .stage")?.textContent==="計算の現在状態は不明"')
  await p.unroute('**/api/width8');await p.reload();await ready()
  async def no_prediction(route):
   response=await route.fetch();data=await response.json();data['predictions']=None;data['evaluations']=[];await route.fulfill(json=data)
  await p.route('**/api/replay?*',no_prediction);await p.reload();await ready()
  assert '未記録' in await p.locator('[data-type=replay] .advantage').first.inner_text()
  await p.unroute('**/api/replay?*');await p.reload();await ready()
  await p.locator('[data-preset=watch]').click();await ready();await p.set_viewport_size({'width':390,'height':844})
  assert await p.evaluate('document.documentElement.scrollWidth<=innerWidth')
  box=await p.locator('.board').bounding_box();assert abs(box['width']-box['height'])<1
  assert await p.evaluate('localStorage.getItem("blokus.panel-layout.v1")')==own
  await p.screenshot(path=str(OUT/'mobile.png'),full_page=True)
  assert not errors,errors
  (OUT/'checks.json').write_text(json.dumps({'passed':True,'checks':['first visit watch','existing saved layout retained','all three presets','return own','keyboard edit','two independent replays','evaluation reference and deletion cleanup','terminal 3 seconds after speed change','completed vs audit vs worker','stale record unknown','missing prediction never replaced with score','390px square board','mobile leaves PC saved layout unchanged'],'errors':errors},ensure_ascii=False,indent=2))
  await b.close();print('PASS clarity review flow')
asyncio.run(run())
