"""Exact fixed policy with fused native observation; buffers are synchronous only."""
from .nnue_policy_fast import CachedPolicy
class FusedPolicy(CachedPolicy):
 def __init__(self,agent):
  self.packer=None
  super().__init__(agent)
 def _observation(self,s):
  return self.packer(s) if self.packer is not None else self.agent._observation(s)
