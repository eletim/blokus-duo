# cython: boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True
"""Fixed-weight native policy. Both modes use float32, with explicit rounding differences."""
import numpy as np
from libc.math cimport tanhf
cdef extern from "time.h":
 struct timespec:
  long tv_sec
  long tv_nsec
 int CLOCK_MONOTONIC
 int clock_gettime(int,timespec*)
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
cdef double now():
 cdef timespec t
 clock_gettime(CLOCK_MONOTONIC,&t)
 return t.tv_sec+t.tv_nsec*1e-9
cdef class NativePolicyKernel:
 cdef float[:,::1] c1,c2,gw,pw,vw,emb
 cdef float[::1] b1,b2,gb,pb,po,vo,vb,prior
 cdef float pob,vob
 cdef int channels
 def __init__(self,m):
  def ar(t):return np.ascontiguousarray(t.detach().cpu().numpy(),dtype=np.float32)
  self.channels=m.channels
  self.c1=ar(m.conv[0].weight.reshape(8,-1).T);self.b1=ar(m.conv[0].bias)
  self.c2=ar(m.conv[2].weight.reshape(8,-1).T);self.b2=ar(m.conv[2].bias)
  self.gw=ar(m.global_net[1].weight.T);self.gb=ar(m.global_net[1].bias)
  self.pw=ar(m.policy[0].weight.T);self.pb=ar(m.policy[0].bias);self.po=ar(m.policy[2].weight.flatten());self.pob=float(m.policy[2].bias.item())
  self.vw=ar(m.value[0].weight.T);self.vb=ar(m.value[0].bias);self.vo=ar(m.value[2].weight.flatten());self.vob=float(m.value[2].bias.item())
  self.emb=ar(m.position.weight);self.prior=ar(m.prior)
 def forward(self,unsigned char[:,:,::1] board,float[::1] state,float[:,::1] x,long[:,::1] cells,int mode=0,bint profile=False):
  cdef float f1[1568],f2[1568],sg[81],prefix[64],h[64],parts[144],v,acc,priorv,den
  cdef int c,k,i,j,y,xx,dy,dx,iy,ix,src,o,n=x.shape[0],q,count
  cdef double t0=now(),t1,t2,t3,t4
  assert board.shape[0]==self.channels and board.shape[1]==14 and board.shape[2]==14
  assert state.shape[0]==49 and x.shape[1]==39 and cells.shape[0]==n and cells.shape[1]==5
  assert mode in (0,1,2,3)
  out=np.empty(n,dtype=np.float32)
  cdef float[::1] logits=out
  for y in range(14):
   for xx in range(14):
    for o in range(8):h[o]=self.b1[o]
    for c in range(self.channels):
     for dy in range(3):
      iy=y+dy-1
      for dx in range(3):
       ix=xx+dx-1
       if 0<=iy<14 and 0<=ix<14:
        v=board[c,iy,ix];k=c*9+dy*3+dx
        for o in range(8):h[o]=h[o]+v*self.c1[k,o]
    for o in range(8):f1[o*196+y*14+xx]=h[o] if h[o]>0 else 0
  for y in range(14):
   for xx in range(14):
    for o in range(8):h[o]=self.b2[o]
    for c in range(8):
     for dy in range(3):
      iy=y+dy-1
      for dx in range(3):
       ix=xx+dx-1
       if 0<=iy<14 and 0<=ix<14:
        v=f1[c*196+iy*14+ix];k=c*9+dy*3+dx
        for o in range(8):h[o]=h[o]+v*self.c2[k,o]
    for o in range(8):f2[o*196+y*14+xx]=h[o] if h[o]>0 else 0
  t1=now()
  for o in range(32):sg[o]=self.gb[o]
  for i in range(1568):
   v=f2[i]
   for o in range(32):sg[o]=sg[o]+v*self.gw[i,o]
  for o in range(32):sg[o]=tanhf(sg[o])
  for i in range(49):sg[32+i]=state[i]
  for o in range(64):h[o]=self.vb[o]
  for i in range(81):
   for o in range(64):h[o]=h[o]+sg[i]*self.vw[i,o]
  acc=self.vob
  for o in range(64):acc=acc+tanhf(h[o])*self.vo[o]
  value=tanhf(acc);t2=now()
  for o in range(64):prefix[o]=self.pb[o]
  if mode%2==1:
   for i in range(81):
    for o in range(64):prefix[o]=prefix[o]+sg[i]*self.pw[i,o]
  for i in range(81):parts[i]=sg[i]
  for q in range(n):
   for i in range(39):parts[81+i]=x[q,i]
   count=0
   for j in range(5):
    src=cells[q,j]
    if src<0 or src>196:raise ValueError('invalid cell')
    if src!=196:count+=1
   den=count if count>0 else 1
   for i in range(16):
    acc=0
    for j in range(5):acc=acc+self.emb[cells[q,j],i]
    parts[120+i]=acc/den
   for i in range(8):
    acc=0
    for j in range(5):
     src=cells[q,j]
     if src!=196:acc=acc+f2[i*196+src]
    parts[136+i]=acc/den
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
   for i in range(12):priorv=priorv+x[q,i]*self.prior[i]
   logits[q]=acc+priorv
  t3=now()
  return out,float(value),({'conv':t1-t0,'global_value':t2-t1,'gather_linear_tanh_prior':t3-t2,'native_total':t3-t0} if profile else None)
