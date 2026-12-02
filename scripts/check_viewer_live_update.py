import json,copy,urllib.request
from pathlib import Path
from playwright.sync_api import sync_playwright
base=json.load(urllib.request.urlopen('http://100.95.30.96:8766/api/live'));game=json.loads(Path('artifacts/viewer-live-review/completed-game.json').read_text());models={m['id']:m for m in base['registry']['models']};phase=[0]
with sync_playwright() as p:
 b=p.chromium.launch(executable_path='/usr/bin/google-chrome',args=['--no-sandbox']);page=b.new_page()
 def reply(route):
  d=copy.deepcopy(base);g=copy.deepcopy(game);g.update(done=False,status='thinking');g.pop('result',None);g['models']=[models['g9' if phase[0]<2 else 'g10'],models['gen4']];g['latest_seat']=0;g['frame']['done']=False;d.update(active=True,validating=False,game=g,pending_new=phase[0]==1);d['registry']['latest']='g9' if phase[0]==0 else 'g10';route.fulfill(json=d)
 page.route('**/api/live',reply);page.goto('http://100.95.30.96:8766/viewer');page.wait_for_function('document.querySelector(".live-match")?.textContent.includes("第9世代")');phase[0]=1;page.wait_for_function('document.querySelector(".live-match").textContent.includes("次局")');assert '第9世代' in page.locator('.live-match').inner_text();phase[0]=2;page.wait_for_function('document.querySelector(".live-match").textContent.includes("第10世代")');assert '次局' not in page.locator('.live-match').inner_text();b.close()
Path('artifacts/viewer-live-review/model-update-ui.json').write_text(json.dumps(dict(kind='isolated browser response fixture using existing verified g9/g10 metadata',current_game_fixed=True,pending_notice=True,next_game_updated=True),indent=2))
