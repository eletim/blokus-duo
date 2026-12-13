"""Touch pointer and mobile controls on the deployed Viewer."""
import asyncio,json
from pathlib import Path
from playwright.async_api import async_playwright
async def main():
 async with async_playwright() as pw:
  b=await pw.chromium.launch(executable_path='/usr/bin/google-chrome',headless=True,args=['--no-sandbox'])
  ctx=await b.new_context(viewport={'width':1200,'height':1000},has_touch=True)
  p=await ctx.new_page();await p.goto('http://100.95.30.96:8766/viewer');await p.wait_for_function('window.viewerState && viewerState().players[0]?.loaded',timeout=120000)
  await p.locator('#edit').tap();r=p.locator('[data-id=replay-1]');await r.locator('[name=w]').fill('8');await r.locator('[name=h]').fill('13');await r.get_by_role('button',name='適用',exact=True).tap()
  box=await r.locator('.handle').bounding_box();cw=(await p.locator('#desk').bounding_box())['width']/20;client=await ctx.new_cdp_session(p);x,y=box['x']+25,box['y']+18
  await client.send('Input.dispatchTouchEvent',{'type':'touchStart','touchPoints':[{'x':x,'y':y}]})
  await client.send('Input.dispatchTouchEvent',{'type':'touchMove','touchPoints':[{'x':x+cw,'y':y+60}]})
  await client.send('Input.dispatchTouchEvent',{'type':'touchEnd','touchPoints':[]})
  state=await p.evaluate('viewerState().layout');assert state['panels'][0]['x']==1 and state['panels'][0]['y']==1
  mobile=await b.new_context(viewport={'width':390,'height':844},has_touch=True,is_mobile=True)
  await mobile.add_init_script('localStorage.setItem("blokus.panel-layout.v1",'+json.dumps(json.dumps(state))+')')
  p=await mobile.new_page();await p.goto('http://100.95.30.96:8766/viewer');await p.wait_for_function('window.viewerState && viewerState().players[0]?.loaded',timeout=120000)
  await p.locator('#edit').tap();r=p.locator('[data-id=replay-1]');await r.locator('[name=x]').fill('1');await r.get_by_role('button',name='適用',exact=True).tap();await p.wait_for_function('viewerState().layout.panels[0].x===0')
  await r.locator('.step').tap();await p.wait_for_function('viewerState().players[0].ply===1')
  assert await p.evaluate('document.documentElement.scrollWidth<=390')
  Path('artifacts/viewer-panels/touch.json').write_text(json.dumps({'tablet_touch_drag':True,'mobile_numeric_and_step':True,'horizontal_overflow':False},indent=2))
  await b.close()
asyncio.run(main())
