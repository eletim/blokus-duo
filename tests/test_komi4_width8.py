import numpy as np
import pytest
from scripts import komi4_width8 as w

def test_fixed_evaluation_groups_and_asymmetric_frozen_opponent_width():
 a=w.task('benchmark',4,0,'prior',0,1751401);b=w.task('benchmark',4,10,'prior',1,1751403)
 assert (a['group'],a['prefix_seed'],a['prefix_plies'])==(b['group'],b['prefix_seed'],b['prefix_plies'])
 assert a['width']==a['opponent_width']==8 and a['budget_ms']==500 and a['max_depth']==6
 assert w.task('benchmark',4,0,'gen4')['opponent_width']==4
 assert len({w.task(split,4)['prefix_seed'] for split in ['benchmark','selection','final','validation','test','train']})==6

def test_training_standard_does_not_change_evaluation_rule():
 t=w.task('train',0,1);q=w.task('benchmark',0,1)
 assert t['opening']=='standard' and t['prefix_plies']==0
 assert t['noise_early']>t['noise_late']>0
 assert q['noise_early']==q['noise_late']==0 and q['prefix_plies']>0
 assert t['budget_ms']==200 and t['width']==8

def test_replay_weight_is_by_group_mass_not_position_count():
 def data(n):return {k:np.ones(n) for k in ['b','st','ex','y','w']}
 x=w.pack_training(data(2),[data(3)], [data(5)])
 assert np.allclose([x['w'][:5].sum(),x['w'][5:8].sum(),x['w'][8:].sum()],[.25,.25,.5])
 x=w.pack_training(data(2),[],[data(5)])
 assert np.allclose([x['w'][:5].sum(),x['w'][5:].sum()],[.5,.5])

def test_existing_game_is_not_resubmitted_and_mismatched_model_is_rejected(tmp_path,monkeypatch):
 monkeypatch.setattr(w,'R',tmp_path)
 model=tmp_path/'model';model.write_bytes(b'frozen')
 t=w.task('train',1,1)
 w.write(tmp_path/'games'/(t['id']+'.json.gz'),dict(task=t,model_sha256=w.sha(model),seconds=3))
 assert w.game((t,str(model)))['existing'] is True
 model.write_bytes(b'changed')
 with pytest.raises(AssertionError):w.game((t,str(model)))
