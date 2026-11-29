import pytest
from scripts.summarize_komi4_choice import matched_choices
from scripts.summarize_komi4_choice import phase_times

def test_cumulative_progress_times_are_not_summed():
 events=[dict(stage='plan-frozen',at=10),dict(stage='final-margin-w4',at=20,completed=32,seconds=8),dict(stage='final-margin-w4',at=30,completed=64,seconds=18)]
 assert phase_times(events)['final_match_seconds']==18
 assert phase_times(events)['total_computation_wall_seconds'] is None
 events.append(dict(stage='computation-complete',at=40))
 assert phase_times(events)['total_computation_wall_seconds']==30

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
