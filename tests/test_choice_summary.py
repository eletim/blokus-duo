import pytest
from scripts.summarize_komi4_choice import matched_choices

def game(move,seed=1):
 return dict(task=dict(group='opening',seed=seed,seat=0,opponent='gen4'),prefix=[[0]],moves=[[0],move],stats=[dict(agent='candidate')])

def test_pair_only_identical_opening_and_do_not_count_seeds_as_groups():
 a=[game([1],1),game([1],2)];b=[game([2],1),game([1],2)]
 r=matched_choices(a,b)
 assert r['decisions']==2 and r['groups']==1 and r['rate']==.5
 b[0]['prefix']=[[3]]
 with pytest.raises(ValueError):matched_choices(a,b)

def test_reject_missing_or_duplicate_conditions():
 with pytest.raises(ValueError):matched_choices([game([1])],[game([1],2)])
 with pytest.raises(ValueError):matched_choices([game([1]),game([1])],[game([1])])
