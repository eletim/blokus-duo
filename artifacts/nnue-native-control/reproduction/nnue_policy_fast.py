"""Fixed-weight policy inference alternatives; no training/candidate pruning."""
import torch
from torch import nn
from .ppo_policy import collate
from .engine import State
class FactoredPolicy(nn.Module):
 def __init__(self,model):
  super().__init__();self.original=model
 def forward(self,board,state,x,cells,mask):
  m=self.original;f=m.conv(board.float());g=m.global_net(f);b,n=x.shape[:2];count=(cells!=196).sum(-1).clamp_min(1).unsqueeze(-1)
  pos=m.position(cells).sum(-2)/count;flat=nn.functional.pad(f.flatten(2),(0,1));idx=cells.reshape(b,1,-1).expand(-1,8,-1);local=flat.gather(2,idx).reshape(b,8,n,5).sum(-1).transpose(1,2)/count
  state_g=torch.cat((g,state),-1);dynamic=torch.cat((x,pos,local),-1);w=m.policy[0].weight
  a=nn.functional.linear(state_g,w[:,:81],m.policy[0].bias)[:,None,:]+nn.functional.linear(dynamic,w[:,81:],None)
  logits=x[...,:12]@m.prior+m.policy[2](torch.tanh(a)).squeeze(-1)
  return logits.masked_fill(~mask,-float('inf')),m.value(state_g).squeeze(-1)
def traced(model,example):
 with torch.inference_mode():return torch.jit.freeze(torch.jit.trace(model.eval(),example,check_trace=True).eval())

class CachedPolicy:
 """Single-state exact cache: share fallback inference with root ordering."""
 def __init__(self,agent):
  self.agent=agent;self.device=agent.device;self.model=traced(agent.model,collate([agent._observation(State())[0]],'cpu'));self.cache=None;self.hits=0
 def _observation(self,s):return self.agent._observation(s)
 def infer(self,s):
  key=(tuple(s.boards),tuple(s.remaining),tuple(s.last),s.turn,s.passes)
  if self.cache is not None and self.cache[0]==key:self.hits+=1;return self.cache[1]
  obs,qs=self._observation(s);b,st,x,cells=obs
  args=(torch.from_numpy(b).unsqueeze(0),torch.from_numpy(st).unsqueeze(0),torch.from_numpy(x).unsqueeze(0),torch.from_numpy(cells).unsqueeze(0),torch.ones((1,len(x)),dtype=torch.bool))
  with torch.inference_mode():l,v=self.model(*args)
  out=(l[0],float(v.item()),qs);self.cache=(key,out);return out
 def act(self,s,rng):
  import numpy as np
  scores,_,qs=self.infer(s);a=scores.numpy();ix=int(rng.choice(np.flatnonzero(a>=a.max()-1e-7)));return qs[ix].move if qs else None
