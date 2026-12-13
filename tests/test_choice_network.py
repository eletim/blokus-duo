import torch
from blokus.choice_network import ChoiceNet,ChoiceEvaluator
from blokus.margin_network import MarginNet,terminal_margin
from blokus.engine import State

def test_transfer_preserves_margin():
 torch.set_num_threads(1);old=MarginNet();new=ChoiceNet();new.load_state_dict(old.state_dict(),strict=False)
 b=torch.zeros(3,4,14,14);st=torch.zeros(3,50);st[:,49]=torch.tensor([1.,-1.,1.]);ex=torch.zeros(3,252)
 m,l=new.both(b,st,ex);assert torch.allclose(m,old(b,st,ex));assert l.shape==(3,3)

def test_komi_terminal_wdl():
 e=ChoiceEvaluator.__new__(ChoiceEvaluator);s=State();s.passes=2
 m,p=e.predictions(s);assert m==terminal_margin(s)==-4;assert p==[1.,0.,0.];assert e(s)==-1
 s.turn=1;m,p=e.predictions(s);assert m==4 and p==[0.,0.,1.]
