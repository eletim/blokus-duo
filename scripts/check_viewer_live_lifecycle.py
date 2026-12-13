import json,time,urllib.request
from pathlib import Path
from playwright.sync_api import sync_playwright
base='http://100.95.30.96:8766';out=Path('artifacts/viewer-live-review');checks=[]
def status():return json.load(urllib.request.urlopen(base+'/api/live'))
def wait(pred,seconds=25):
 end=time.time()+seconds
 while time.time()<end:
  x=status()
  if pred(x):return x
  time.sleep(.3)
 raise AssertionError(status())
with sync_playwright() as p:
 b=p.chromium.launch(executable_path='/usr/bin/google-chrome',args=['--no-sandbox']);c=b.new_context(viewport={'width':1440,'height':900});a=c.new_page();a.goto(base+'/viewer');a.wait_for_function('document.querySelector(".start") && !document.querySelector(".start").disabled');a.locator('.start').click();first=wait(lambda x:x['active']);pid=first['pid'];a.reload();a.wait_for_selector('.live-state');wait(lambda x:not x['active']);a.wait_for_function('!document.querySelector(".start").disabled');checks.append('last-view reload stops; no automatic duplicate restart');a.locator('.start').click();pid=wait(lambda x:x['active'])['pid']
 d=b.new_context(viewport={'width':390,'height':844});other=d.new_page();other.goto(base+'/viewer');other.wait_for_selector('.live-state');wait(lambda x:x['subscribers']>=2);assert status()['pid']==pid;checks.append('two contexts share worker')
 other.close();wait(lambda x:x['subscribers']==1);assert status()['active'];checks.append('one closes other remains')
 c.set_offline(True);wait(lambda x:not x['active'],25);checks.append('network loss lease expires and worker stops')
 c.set_offline(False);a.reload();a.wait_for_function('document.querySelector(".start") && !document.querySelector(".start").disabled');assert not status()['active'];checks.append('reconnect does not restart')
 a.locator('.start').click();wait(lambda x:x['active']);a.close();wait(lambda x:not x['active']);checks.append('last tab closes worker stops')
 b.close()
(out/'lifecycle.json').write_text(json.dumps(checks,indent=2));print(checks)
