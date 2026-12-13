import json
from blokus import continuation_console as c

def test_candidate_acceptance_and_training_are_distinct(tmp_path,monkeypatch):
 monkeypatch.setattr(c,'R',tmp_path);task={'id':'one','generation':11}
 assert c.teacher_info(task)['status']=='学習候補・採否未確定'
 (tmp_path/'train-g11-acceptance.json').write_text(json.dumps({'accepted':['one'],'rejected':[{'id':'two','reason':'duplicate-trajectory'}]}))
 assert c.teacher_info(task)['status']=='採用済み・学習未完'
 assert c.teacher_info({'id':'two','generation':11})['status']=='除外：duplicate-trajectory'
 (tmp_path/'features').mkdir();(tmp_path/'features/train-g11.json').write_text(json.dumps({'game_ids':['one']}))
 (tmp_path/'training').mkdir()
 for seed in [1751401,1751402]: (tmp_path/f'training/g11-{seed}.json').write_text('{}')
 assert not c.teacher_info(task)['trained']
 (tmp_path/'training/g11-1751403.json').write_text('{}')
 assert c.teacher_info(task)['trained']
 assert not c.teacher_info({'id':'two','generation':11})['trained']

def test_only_finished_new_teacher_files_are_listed(tmp_path,monkeypatch):
 monkeypatch.setattr(c,'R',tmp_path);(tmp_path/'games').mkdir()
 for name in ['train-g11-00000-self-0-1751401.json.gz','train-g11-00001-self-0-1751401.json.gz.tmp','benchmark-g11-0.json.gz','train-g10-0.json.gz']:(tmp_path/'games'/name).write_bytes(b'')
 assert len(c.games('train-g11'))==1
 assert c.games('../games')==[] and c.games('benchmark-g11')==[] and c.games('train-g10')==[]

def test_live_registry_discovers_completed_g11_without_collision(tmp_path,monkeypatch):
 import hashlib,torch
 from blokus import live_worker as w
 from blokus.margin_network import MarginNet
 monkeypatch.setattr(w,'ROOT',tmp_path);monkeypatch.setattr(w,'R',tmp_path/'live');(tmp_path/'live').mkdir()
 old=tmp_path/'artifacts/komi4-width8';new=tmp_path/'artifacts/komi4-width8-next'
 for root in [old,new]:(root/'models').mkdir(parents=True);(root/'training').mkdir()
 def model(root,g):
  path=root/f'models/g{g}-1751401.pt';torch.save({'model':MarginNet().state_dict(),'generation':g,'komi':4},path);return path,hashlib.sha256(path.read_bytes()).hexdigest()
 p,h=model(old,0);(old/'plan.json').write_text(json.dumps({'baseline_models':{'1751401':h}}))
 p,h=model(old,10);(old/'training/g10-1751401.json').write_text(json.dumps({'checkpoint':str(p),'sha256':h,'generation':10}))
 p,h=model(new,11)
 assert w.registry()['latest']=='g10' # checkpoint alone is not completion
 report=new/'training/g11-1751401.json';report.write_text(json.dumps({'checkpoint':str(p),'sha256':'incorrect','generation':11}))
 assert w.registry()['latest']=='g10'
 report.write_text(json.dumps({'checkpoint':str(p),'sha256':h,'generation':11}))
 r=w.registry();assert r['latest']=='g11';assert len({m['id'] for m in r['models']})==len(r['models'])
