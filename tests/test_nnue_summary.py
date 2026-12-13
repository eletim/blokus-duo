import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from nnue_summary import aggregate,values

def test_win_denominator_draw_half_and_seat():
 games=[{'task':{'group':str(i),'seat':0},'adjusted_first_margin':m,'stats':[]} for i,m in enumerate([2,0,-2])]
 d=aggregate(games)
 assert d['wins']==d['draws']==d['losses']==1
 assert d['win_rate']==1/3 and d['score_rate']==.5 and d['mean_margin']==0
 assert values({'task':{'seat':1},'adjusted_first_margin':2}).tolist()==[0.,0.,-2.]
