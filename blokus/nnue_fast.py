"""Independent implementation optimization; frozen evaluator/search unchanged."""
import ctypes,subprocess,json,hashlib,shutil,sys
from pathlib import Path
import numpy as np
from .nnue_cpu import IncrementalEvaluator,indices,bits,categorical,point_base
from .engine import State,play
ROOT=Path(__file__).resolve().parents[1]
def build():
 p=ROOT/'.native/nnue-speed';p.mkdir(parents=True,exist_ok=True);source=Path(__file__).with_name('nnue_native.c');flags=['-O3','-march=native','-ffp-contract=off','-fPIC','-shared','-std=c11'];compiler=[shutil.which('cc')] if shutil.which('cc') else [sys.executable,'-m','ziglang','cc'];subprocess.run([*compiler,*flags,str(source),'-o',str(p/'nnue.so')],check=True)
 (p/'build.json').write_text(json.dumps({'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'flags':flags,'compiler':subprocess.check_output([*compiler,'--version'],text=True),'host_specific':True},indent=2))
class NativeEvaluator(IncrementalEvaluator):
 def __init__(self,net):
  super().__init__(net);self.ht=np.ascontiguousarray(self.h1.T);self.lib=ctypes.CDLL(str(ROOT/'.native/nnue-speed/nnue.so'));P=ctypes.c_void_p
  self.lib.nnue_full.argtypes=[P,P,P,ctypes.c_int,P];self.lib.nnue_delta.argtypes=[P,P,P,P,ctypes.c_int,P];self.lib.nnue_head.argtypes=[P,P,P,P,ctypes.c_float];self.lib.nnue_head.restype=ctypes.c_float
 def full(self,s):
  ids=np.asarray(indices(s),np.int32);out=np.empty(128,np.float32);self.lib.nnue_full(self.w.ctypes.data,self.bias.ctypes.data,ids.ctypes.data,len(ids),out.ctypes.data);return out
 def update(self,parent,child,accumulator):
  ids=[];sign=[]
  for p in range(2):
   for field,off in [('boards',p*196),('remaining',392+p*21)]:
    a,b=getattr(parent,field)[p],getattr(child,field)[p]
    for i in bits(a^b):ids.append(off+i);sign.append(1 if b>>i&1 else -1)
  for a,b in zip(categorical(parent),categorical(child)):
   if a!=b:ids.extend([a,b]);sign.extend([-1,1])
  ids=np.asarray(ids,np.int32);sign=np.asarray(sign,np.int32);out=np.empty(128,np.float32);self.lib.nnue_delta(self.w.ctypes.data,accumulator.ctypes.data,ids.ctypes.data,sign.ctypes.data,len(ids),out.ctypes.data);return out
 def value(self,s,acc):
  base=point_base(s)
  return float(base) if s.done else float(base+32*self.lib.nnue_head(acc.ctypes.data,self.ht.ctypes.data,self.b1.ctypes.data,self.h2.ctypes.data,float(self.b2[0])))
def fast_child(s,m):
 c=State(s.boards.copy(),s.remaining.copy(),s.last.copy(),s.turn,s.passes);play(c,m,validate=False);return c
if __name__=='__main__':build()
