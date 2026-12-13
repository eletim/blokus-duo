import json
from pathlib import Path
import pytest
from blokus.game_archive import Archive,record
from blokus.web_play import Games
from blokus.engine import State
from test_web_play import First


def test_frozen_manifest_matches_selection_and_rejects_changed_code(monkeypatch):
 from blokus import g10_frozen as f
 m=f.verify()
 assert m['representative_seed']==1751401 and set(m['models'])=={'1751401','1751402','1751403'}
 assert m['models']['1751401']['sha256']=='87901e2564006ca70548006f628426afda11f134be4a38d0369961cd61207d7b'
 original=f.sha
 monkeypatch.setattr(f,'sha',lambda p:'changed' if str(p).endswith('choice_search.py') else original(p))
 with pytest.raises(AssertionError,match='frozen runtime changed'):f.verify()


def test_old_session_keeps_model_komi_and_record_after_restart(tmp_path):
 db=Archive(tmp_path);old=Games(First(),archive=db,metadata={'model_hashes':{'gen3':'old-hash'},'code_version':'old'})
 a=old.create(0,'policy',500);old.worker.shutdown();before=db.get(a['id'])
 newer=Games(First(),archive=db,metadata={'model_hashes':{'g10-frozen':'new-hash'}})
 try:
  got=newer.snapshot(a['id']);assert got['mode']=='policy' and got['komi']==0
  assert newer.games[a['id']]['metadata']['model_hashes']['gen3']=='old-hash'
  assert db.get(a['id'])==before
 finally:newer.worker.shutdown()


def test_komi_changes_result_not_raw_score_and_is_fixed_per_game():
 s=State();s.passes=2
 g=dict(state=s,mode='g10-frozen',komi=4,seat=0,history=[],move_stats=[],started_at='test',kind='test',budget=500)
 r=record('test',g,{'model_hashes':{'g10-frozen':'pinned'}})
 assert r['scores'][0]==r['scores'][1]
 assert r['adjusted_scores']==[r['scores'][0],r['scores'][1]+4]
 assert r['winner']==1 and r['result']=='ai_win'
 assert r['model_sha256']=='pinned' and r['rules']['komi_second']==4
