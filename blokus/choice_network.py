"""Research-only margin + W/D/L heads, mover perspective with second +4."""
import torch
from torch import nn
from .margin_network import MarginNet,inputs,terminal_margin

class ChoiceNet(MarginNet):
 def __init__(self):
  super().__init__();self.outcome=nn.Linear(64,3) # loss, draw, win
 def both(self,b,st,extra):
  z=torch.cat((self.global_net(self.conv(b.float())),st,self.mobility_head(extra)),1)
  h=self.head[:-1](z)
  margin=self.head[-1](h).squeeze(-1)*32+(st[:,46]-st[:,47])*89-4*st[:,49]
  return margin,self.outcome(h)
 def forward(self,b,st,extra):return self.both(b,st,extra)[0]

class ChoiceEvaluator:
 def __init__(self,path):
  ck=torch.load(path,map_location='cpu',weights_only=False);assert ck['komi']==4
  self.model=ChoiceNet();self.model.load_state_dict(ck['model']);self.model.eval()
 def predictions(self,s):
  if s.done:
   m=terminal_margin(s);return m,[float(m<0),float(m==0),float(m>0)]
  b,st,e=inputs(s)
  with torch.inference_mode():
   m,l=self.model.both(*[torch.as_tensor(x[None]) for x in (b,st,e)])
   return float(m.item()),l.softmax(-1)[0].tolist()
 def __call__(self,s):
  _,p=self.predictions(s)
  return p[2]-p[0] # 2*(P(win)+0.5*P(draw))-1; uncalibrated model output
