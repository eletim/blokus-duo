"""Development-only exact graph split with an interrupt point between blocks."""
import torch,time
from torch import nn
class Front(nn.Module):
 def __init__(self,m):super().__init__();self.conv=m.conv;self.global_net=m.global_net
 def forward(self,board):
  f=self.conv(board.float());return f,self.global_net(f)
class Back(nn.Module):
 def __init__(self,m):
  super().__init__();self.position=m.position;self.policy=m.policy;self.value=m.value;self.register_buffer('prior',m.prior)
 def forward(self,f,g,state,x,cells,mask):
  b,n=x.shape[:2];count=(cells!=196).sum(-1).clamp_min(1).unsqueeze(-1);pos=self.position(cells).sum(-2)/count;flat=nn.functional.pad(f.flatten(2),(0,1));idx=cells.reshape(b,1,-1).expand(-1,8,-1);local=flat.gather(2,idx).reshape(b,8,n,5).sum(-1).transpose(1,2)/count;sg=torch.cat((g,state),-1);parts=torch.cat((sg[:,None].expand(-1,n,-1),x,pos,local),-1);logits=x[...,:12]@self.prior+self.policy(parts).squeeze(-1);return logits.masked_fill(~mask,-float('inf')),self.value(sg).squeeze(-1)
class SplitPolicy:
 def __init__(self,m,args):
  with torch.inference_mode():
   self.front=torch.jit.freeze(torch.jit.trace(Front(m).eval(),args[0]).eval());f,g=self.front(args[0]);self.back=torch.jit.freeze(torch.jit.trace(Back(m).eval(),(f,g,*args[1:])).eval())
 def __call__(self,*args,deadline=None):
  f,g=self.front(args[0])
  if deadline is not None and time.perf_counter()>=deadline:raise TimeoutError
  return self.back(f,g,*args[1:])
