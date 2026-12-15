# cython: boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True
"""Fixed-weight native policy. Both modes use float32, with explicit rounding differences."""
import numpy as np
from libc.math cimport tanhf
cdef extern from *:
 """
 #include <string.h>
 typedef float policy_v8 __attribute__((vector_size(32)));
 extern policy_v8 _ZGVdN8v_tanhf(policy_v8);
 static void policy_tanh64(float *p) {
   for(int i=0;i<64;i+=8) {policy_v8 x;memcpy(&x,p+i,32);x=_ZGVdN8v_tanhf(x);memcpy(p+i,&x,32);}
 }
 """
 void policy_tanh64(float*)
cdef double policy_now():
 cdef timespec t
 clock_gettime(CLOCK_MONOTONIC,&t)
 return t.tv_sec+t.tv_nsec*1e-9
cdef extern from "nnue_conv_kernels.h":
 void policy_conv_layers(const unsigned char*,int,const float*,const float*,const float*,const float*,float*,int)
cdef extern from "nnue_control_dense.h":
 void control_dense32(const float*,const float*,const float*,float*,int) noexcept nogil
 void control_dense64(const float*,const float*,const float*,float*,int) noexcept nogil
cdef class ControlPolicyKernel:
 cdef float[:,::1] c1,c2,gw,pw,vw,emb
 cdef float[::1] b1,b2,gb,pb,po,vo,vb,prior
 cdef float pob,vob
 cdef int channels,conv_variant
 cdef bint dense_mode
 cdef double t0,t1,t2,t3
 def __init__(self,m,conv_variant=0,dense_mode=False):
  self.dense_mode=dense_mode
  assert conv_variant in (0,1)
  self.conv_variant=conv_variant
  def ar(t):return np.ascontiguousarray(t.detach().cpu().numpy(),dtype=np.float32)
  self.channels=m.channels
  self.c1=ar(m.conv[0].weight.reshape(8,-1).T);self.b1=ar(m.conv[0].bias)
  self.c2=ar(m.conv[2].weight.reshape(8,-1).T);self.b2=ar(m.conv[2].bias)
  self.gw=ar(m.global_net[1].weight.T);self.gb=ar(m.global_net[1].bias)
  self.pw=ar(m.policy[0].weight.T);self.pb=ar(m.policy[0].bias);self.po=ar(m.policy[2].weight.flatten());self.pob=float(m.policy[2].bias.item())
  self.vw=ar(m.value[0].weight.T);self.vb=ar(m.value[0].bias);self.vo=ar(m.value[2].weight.flatten());self.vob=float(m.value[2].bias.item())
  self.emb=ar(m.position.weight);self.prior=ar(m.prior)
 def forward(self,unsigned char[:,:,::1] board,float[::1] state,float[:,::1] x,long[:,::1] cells,int mode=0,bint profile=False):
  assert board.shape[0]==self.channels and board.shape[1]==14 and board.shape[2]==14
  assert state.shape[0]==49 and x.shape[1]==39 and cells.shape[0]==x.shape[0] and cells.shape[1]==5
  assert mode==3
  if np.any(np.asarray(cells)<0) or np.any(np.asarray(cells)>196):raise ValueError('invalid cell')
  out=np.empty(x.shape[0],dtype=np.float32)
  cdef float[::1] logits=out
  value=self.run(&board[0,0,0],&state[0],&x[0,0],&cells[0,0],x.shape[0],&logits[0])
  return out,float(value),({'conv':self.t1-self.t0,'global_value':self.t2-self.t1,'gather_linear_tanh_prior':self.t3-self.t2,'native_total':self.t3-self.t0} if profile else None)
 cdef float run(self,unsigned char* board,float* state,float* x,long* cells,int n,float* logits) except *:
  cdef float f2[1568],sg[81],prefix[64],h[64],parts[144],v,acc,priorv,den,value
  cdef int i,j,src,o,q,count
  cdef int mode=3
  self.t0=policy_now()
  policy_conv_layers(board,self.channels,&self.c1[0,0],&self.b1[0],&self.c2[0,0],&self.b2[0],f2,self.conv_variant)
  self.t1=policy_now()
  if self.dense_mode:control_dense32(f2,&self.gw[0,0],&self.gb[0],sg,1568)
  else:
   for o in range(32):sg[o]=self.gb[o]
   for i in range(1568):
    v=f2[i]
    for o in range(32):sg[o]=sg[o]+v*self.gw[i,o]
  for o in range(32):sg[o]=tanhf(sg[o])
  for i in range(49):sg[32+i]=state[i]
  if self.dense_mode:control_dense64(sg,&self.vw[0,0],&self.vb[0],h,81)
  else:
   for o in range(64):h[o]=self.vb[o]
   for i in range(81):
    for o in range(64):h[o]=h[o]+sg[i]*self.vw[i,o]
  acc=self.vob
  for o in range(64):acc=acc+tanhf(h[o])*self.vo[o]
  value=tanhf(acc);self.t2=policy_now()
  for o in range(64):prefix[o]=self.pb[o]
  if self.dense_mode:control_dense64(sg,&self.pw[0,0],&self.pb[0],prefix,81)
  elif mode%2==1:
   for i in range(81):
    for o in range(64):prefix[o]=prefix[o]+sg[i]*self.pw[i,o]
  for i in range(81):parts[i]=sg[i]
  for q in range(n):
   for i in range(39):parts[81+i]=x[q*39+i]
   count=0
   for j in range(5):
    src=cells[q*5+j]
    if src<0 or src>196:raise ValueError('invalid cell')
    if src!=196:count+=1
   den=count if count>0 else 1
   for i in range(16):
    acc=0
    for j in range(5):acc=acc+self.emb[cells[q*5+j],i]
    parts[120+i]=acc/den
   for i in range(8):
    acc=0
    for j in range(5):
     src=cells[q*5+j]
     if src!=196:acc=acc+f2[i*196+src]
    parts[136+i]=acc/den
   if self.dense_mode:control_dense64(parts+81,&self.pw[81,0],prefix,h,63)
   else:
    for o in range(64):h[o]=prefix[o]
    for i in range(81 if mode%2==1 else 0,144):
     v=parts[i]
     for o in range(64):h[o]=h[o]+v*self.pw[i,o]
   acc=self.pob
   if mode>=2:
    policy_tanh64(h)
    for o in range(64):acc=acc+h[o]*self.po[o]
   else:
    for o in range(64):acc=acc+tanhf(h[o])*self.po[o]
   priorv=0
   for i in range(12):priorv=priorv+x[q*39+i]*self.prior[i]
   logits[q]=acc+priorv
  self.t3=policy_now()
  return value
