"""Explicitly rounded native inference variant; frozen TorchScript reference is separate."""
import torch
from .nnue_fused_policy import FusedPolicy
from .nnue_policy_native import NativePolicyKernel
class NativePolicy(FusedPolicy):
 def __init__(self,agent,mode=3):
  super().__init__(agent);self.kernel=NativePolicyKernel(agent.model);self.mode=mode
 def infer(self,s):
  key=(tuple(s.boards),tuple(s.remaining),tuple(s.last),s.turn,s.passes)
  if self.cache is not None and self.cache[0]==key:self.hits+=1;return self.cache[1]
  obs,qs=self._observation(s);a,v,_=self.kernel.forward(*obs,self.mode)
  out=(torch.from_numpy(a),v,qs);self.cache=(key,out);return out
