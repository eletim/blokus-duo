"""Convolution-only layout variant of the frozen rounded native policy."""
from .nnue_policy_adapter import NativePolicy
from .nnue_policy_conv import ConvPolicyKernel
class ConvPolicy(NativePolicy):
 def __init__(self,agent,variant=0):
  super().__init__(agent,3);self.kernel=ConvPolicyKernel(agent.model,variant)
