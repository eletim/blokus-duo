"""Separate Q12 integer diagnostic; never silently replaces float evaluator."""
import ctypes
import numpy as np
from .nnue_fast import NativeEvaluator
from .nnue_cpu import indices,point_base
class QuantizedEvaluator(NativeEvaluator):
 def __init__(self,net):
  super().__init__(net);q=4096
  def rounded(a,scale,dtype):
   x=np.rint(a.astype(np.float64)*scale);lim=np.iinfo(dtype);assert np.all((x>=lim.min)&(x<=lim.max)),'quantization overflow (no silent saturation)';return np.ascontiguousarray(x,dtype=dtype)
  self.w=rounded(self.w,q,np.int16);self.bias=rounded(self.bias,q,np.int32);self.ht=rounded(self.ht,q,np.int16);self.b1=rounded(self.b1,q*q,np.int64);self.h2=rounded(self.h2,q,np.int16);self.qb2=int(round(float(self.b2[0])*q**3))
  self.bound_acc=int(np.max(np.abs(self.w.astype(np.int64))))*483+int(np.max(np.abs(self.bias.astype(np.int64))))
  self.bound_head=int(np.max(np.abs(self.ht.astype(np.int64))))*128*q+int(np.max(np.abs(self.b1)))
  self.bound_out=self.bound_head*32*int(np.max(np.abs(self.h2.astype(np.int64))))+abs(self.qb2)
  assert self.bound_acc<2**31 and self.bound_out<2**63
  P=ctypes.c_void_p;self.lib.nnue_qfull.argtypes=[P,P,P,ctypes.c_int,P];self.lib.nnue_qdelta.argtypes=[P,P,P,P,ctypes.c_int,P];self.lib.nnue_qhead.argtypes=[P,P,P,P,ctypes.c_int64];self.lib.nnue_qhead.restype=ctypes.c_double
 def full(self,s):
  ids=np.asarray(indices(s),np.int32);out=np.empty(128,np.int32);self.lib.nnue_qfull(self.w.ctypes.data,self.bias.ctypes.data,ids.ctypes.data,len(ids),out.ctypes.data);return out
 def update(self,parent,child,accumulator):
  # Derive sparse delta using feature identity, not a full evaluation.
  from .nnue_cpu import bits,categorical
  ids=[];sign=[]
  for p in range(2):
   for field,off in [('boards',p*196),('remaining',392+p*21)]:
    a,b=getattr(parent,field)[p],getattr(child,field)[p]
    for i in bits(a^b):ids.append(off+i);sign.append(1 if b>>i&1 else -1)
  for a,b in zip(categorical(parent),categorical(child)):
   if a!=b:ids.extend([a,b]);sign.extend([-1,1])
  ids=np.asarray(ids,np.int32);sign=np.asarray(sign,np.int32);out=np.empty(128,np.int32);self.lib.nnue_qdelta(self.w.ctypes.data,accumulator.ctypes.data,ids.ctypes.data,sign.ctypes.data,len(ids),out.ctypes.data);return out
 def value(self,s,acc):
  base=point_base(s)
  return float(base) if s.done else base+32*self.lib.nnue_qhead(acc.ctypes.data,self.ht.ctypes.data,self.b1.ctypes.data,self.h2.ctypes.data,self.qb2)
