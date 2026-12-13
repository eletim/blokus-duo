import pytest
from scripts.choice_diagnostic_summary import comparison, summarize


def test_missing_roots_and_pass_are_not_omissions():
    rows=[dict(group=str(i),runs=dict(a=dict(move=[1],stats=stats),
                                    b=dict(move=move,stats={})))
          for i,(stats,move) in enumerate([
              ({'root_moves':[[1]]},[2]), ({},[2]),
              ({'root_moves':[[1]]},None), ({'root_moves':[[1],[2]]},[2])])]
    result=comparison(rows,'a','b')
    assert result['positions']==4 and result['changed']==4
    assert result['root_sets_available']==2
    assert result['reference_move_omitted']==1 and result['omission_rate']==.5


def test_incomplete_diagnostic_cannot_be_presented_as_complete():
    with pytest.raises(ValueError,match='64 independent'):
        summarize({'rows':[]})
    rows=[dict(group=str(i),runs={'margin-w4':{}}) for i in range(64)]
    rows[-1]['runs']={}
    with pytest.raises(ValueError,match='Incomplete'):
        summarize({'rows':rows})
