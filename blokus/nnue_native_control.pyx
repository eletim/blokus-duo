# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""Fused CPU state/accumulator/head/search. Fixed policy remains an exact callback."""
from libc.stdint cimport uint64_t,uint32_t,int32_t
from libc.string cimport memcpy,memset
from libc.math cimport INFINITY
from cpython.bytes cimport PyBytes_FromStringAndSize
import numpy as np
from .engine import State,PLACEMENTS,Move,SIZES
cdef extern from "time.h":
    cdef struct timespec:
        long tv_sec
        long tv_nsec
    int clock_gettime(int, timespec*) noexcept nogil
    int CLOCK_MONOTONIC
cdef extern from "nnue_native.c":
    void nnue_full(const float*,const float*,const int32_t*,int,float*) noexcept nogil
    float nnue_head(const float*,const float*,const float*,const float*,float) noexcept nogil
cdef extern from "ppo_native.c":
    int ppo_scan(const uint64_t*,uint32_t,int,const uint64_t*,const int32_t*,const float*,int32_t*,float*,int) noexcept nogil
cdef struct Position:
    uint64_t board[8]
    uint32_t remaining[2]
    int32_t last[2]
    int32_t turn
    int32_t passes
cdef double now() noexcept nogil:
    cdef timespec ts
    clock_gettime(CLOCK_MONOTONIC,&ts)
    return ts.tv_sec+ts.tv_nsec*1e-9
cdef object skey(Position* s):return PyBytes_FromStringAndSize(<char*>s,sizeof(Position))
cdef void from_state(object s,Position* z) except *:
    cdef int p,j
    memset(z,0,sizeof(Position))
    for p in range(2):
        for j in range(4):z.board[p*4+j]=(s.boards[p]>>(64*j))&((1<<64)-1)
        z.remaining[p]=s.remaining[p];z.last[p]=21 if s.last[p] is None else s.last[p]
    z.turn=s.turn;z.passes=s.passes
cdef object to_state(Position* z):
    cdef int p,j
    boards=[]
    for p in range(2):
        v=0
        for j in range(4):v|=int(z.board[p*4+j])<<(64*j)
        boards.append(v)
    return State(boards,[z.remaining[0],z.remaining[1]],[None if z.last[p]==21 else z.last[p] for p in range(2)],z.turn,z.passes)

include "nnue_control_kernel.pxi"
from libc.stdlib cimport malloc,free,qsort
cdef extern from "nnue_integrated_scan.h":
    int ppo_scan_grouped(const uint64_t*,uint32_t,const int32_t*,const uint64_t*,const int32_t*,const float*,int32_t*,float*,int) noexcept nogil
cdef extern from *:
    int __builtin_ctzll(unsigned long long) noexcept nogil
cdef struct RankItem:
    float value
    int index
cdef int compare_rank(const void* a,const void* b) noexcept nogil:
    cdef float x=(<RankItem*>a).value,y=(<RankItem*>b).value
    return -1 if x>y else 1 if x<y else 0

cdef extern from "nnue_control_map.h":
    ctypedef struct ControlEntry:
        double value
        size_t start
        int depth,flag,count
    ctypedef struct ControlMap:
        ControlEntry *entries
        int *moves
        size_t used,capacity,move_used,move_capacity,probes
    void control_free(ControlMap*) noexcept nogil
    void control_clear(ControlMap*) noexcept nogil
    ControlEntry* control_find(ControlMap*,const void*,size_t,int) noexcept nogil
    ControlEntry* control_put(ControlMap*,const void*,size_t,int) noexcept nogil
    int control_moves(ControlMap*,size_t) noexcept nogil
    size_t control_bytes(ControlMap*) noexcept nogil

cdef class NativeControlSearch:
    cdef object policy,ev,geometry,pieces,move_ids,obs_arrays,tables_obj
    cdef ControlMap cache
    cdef int control_mode
    cdef uint64_t[:,::1] all_geometry
    cdef int32_t[::1] ids
    cdef float[:,:,::1] fixed
    cdef float[:,::1] features
    cdef float[::1] state_features
    cdef unsigned char[::1] board_features
    cdef long[:,::1] all_cells,packed_cells
    cdef float[:,::1] weights,ht
    cdef float[::1] bias,b1,h2
    cdef uint64_t[:,::1] bits
    cdef int32_t[::1] piece
    cdef int sizes[21]
    cdef float b2
    cdef double deadline,budget,policy_seconds,value_seconds,acc_seconds
    cdef long nodes,visits,hits,cutoffs,pcalls,vcalls
    cdef int width,maxdepth,iteration,visited
    cdef public object stats
    cdef ControlPolicyKernel native_policy
    cdef object logits_obj
    cdef float[::1] native_logits
    cdef RankItem* rankbuf
    cdef int integration_mode
    cdef bint first_policy
    cdef public long rank_fallbacks
    cdef object neighbors_obj
    cdef uint64_t[:,:,::1] neighbors
    cdef int32_t offsets[22]
    def __init__(self,policy,budget_ms=500,width=8,max_depth=6,prune=True,value_evaluator=None,integration_mode=4,control_mode=1):
        if not prune:raise ValueError('fused reference uses TT/alpha-beta; no unpruned mode')
        if budget_ms<=0 or width<1 or max_depth not in (2,4,6,48):raise ValueError('invalid limits')
        self.policy=policy;self.ev=value_evaluator;self.budget=budget_ms;self.width=width;self.maxdepth=max_depth
        self.weights=self.ev.w;self.bias=self.ev.bias;self.ht=self.ev.ht;self.b1=self.ev.b1;self.h2=self.ev.h2.reshape(-1);self.b2=float(self.ev.b2[0])
        self.geometry=np.array([[(q.bits>>(j*64))&((1<<64)-1) for j in range(4)] for q in PLACEMENTS],dtype=np.uint64);self.bits=self.geometry
        self.pieces=np.array([q.move.piece for q in PLACEMENTS],dtype=np.int32);self.piece=self.pieces;self.move_ids={q.move:i for i,q in enumerate(PLACEMENTS)}
        for i in range(21):self.sizes[i]=SIZES[i]
        self.stats={}
        if integration_mode not in (1,2,3,4):raise ValueError('integration mode')
        self.integration_mode=integration_mode
        if control_mode not in (1,2,3):raise ValueError("control mode")
        self.control_mode=control_mode
        self.native_policy=ControlPolicyKernel(policy.agent.model,1,control_mode>=3)
        self.logits_obj=np.empty(len(PLACEMENTS),np.float32);self.native_logits=self.logits_obj
        self.rankbuf=<RankItem*>malloc(len(PLACEMENTS)*sizeof(RankItem))
        if self.rankbuf==NULL:raise MemoryError()
        self.rank_fallbacks=0
        self.neighbors_obj=np.zeros((196,2,4),np.uint64);self.neighbors=self.neighbors_obj
        for i in range(196):
            r,c=divmod(i,14)
            for dr in range(-1,2):
                for dc in range(-1,2):
                    rr,cc=r+dr,c+dc
                    if rr<0 or rr>=14 or cc<0 or cc>=14 or (dr==0 and dc==0):continue
                    j=rr*14+cc;side=0 if dr!=0 and dc!=0 else 1
                    self.neighbors[i,side,j//64]|=(<uint64_t>1)<<(j%64)
        assert all(PLACEMENTS[i].move.piece<=PLACEMENTS[i+1].move.piece for i in range(len(PLACEMENTS)-1))
        for p in range(21):self.offsets[p]=next(i for i,q in enumerate(PLACEMENTS) if q.move.piece==p)
        self.offsets[21]=len(PLACEMENTS)
        from .ppo_native import tables
        self.tables_obj=tuple(x.copy() for x in tables());self.all_geometry=self.tables_obj[0];self.fixed=self.tables_obj[2];self.all_cells=self.tables_obj[3]
        self.obs_arrays=(np.empty((6,14,14),np.uint8),np.empty(49,np.float32),np.empty((len(PLACEMENTS),39),np.float32),np.empty((len(PLACEMENTS),5),np.int64),np.empty(len(PLACEMENTS),np.int32))
        self.board_features=self.obs_arrays[0].reshape(-1);self.state_features=self.obs_arrays[1];self.features=self.obs_arrays[2];self.packed_cells=self.obs_arrays[3];self.ids=self.obs_arrays[4]
    cdef void check(self) except *:
        if now()>=self.deadline:raise TimeoutError
    cdef void add(self,float* acc,int index,int sign) noexcept nogil:
        cdef int j
        for j in range(128):acc[j]+=sign*self.weights[index,j]
    cdef void full(self,Position* s,float* acc) noexcept nogil:
        cdef int32_t ids[483]
        cdef int n=0,p,i
        for p in range(2):
            for i in range(196):
                if s.board[p*4+i//64]&((<uint64_t>1)<<(i%64)):ids[n]=p*196+i;n+=1
        for p in range(2):
            for i in range(21):
                if s.remaining[p]&((<uint32_t>1)<<i):ids[n]=392+p*21+i;n+=1
        for p in range(2):ids[n]=434+p*22+s.last[p];n+=1
        ids[n]=478+s.turn;n+=1;ids[n]=480+s.passes;n+=1
        nnue_full(&self.weights[0,0],&self.bias[0],ids,n,acc)
    cdef void descend(self,Position* s,int move,float* acc,Position* child,float* out) noexcept nogil:
        cdef int i,p=s.turn,pc,oldpass=s.passes
        memcpy(child,s,sizeof(Position));memcpy(out,acc,128*sizeof(float))
        if move<0:child.passes+=1
        else:
            pc=self.piece[move]
            for i in range(196):
                if self.bits[move,i//64]&((<uint64_t>1)<<(i%64)):self.add(out,p*196+i,1)
            for i in range(4):child.board[p*4+i]|=self.bits[move,i]
            child.remaining[p]&=~((<uint32_t>1)<<pc);self.add(out,392+p*21+pc,-1)
            if child.last[p]!=pc:
                self.add(out,434+p*22+child.last[p],-1);self.add(out,434+p*22+pc,1)
            child.last[p]=pc;child.passes=0
        self.add(out,478+p,-1);child.turn=1-p;self.add(out,478+child.turn,1)
        if oldpass!=child.passes:self.add(out,480+oldpass,-1);self.add(out,480+child.passes,1)
    cdef int score(self,Position* s,int p) noexcept nogil:
        cdef int i,v=0
        if s.remaining[p]==0:return 20 if s.last[p]==0 else 15
        for i in range(21):
            if s.remaining[p]&((<uint32_t>1)<<i):v-=self.sizes[i]
        return v
    cdef double value(self,Position* s,float* acc) noexcept nogil:
        cdef double v=(self.score(s,0)-self.score(s,1)-4)*(1 if s.turn==0 else -1)
        if s.passes>=2:return v
        return v+32.0*nnue_head(acc,&self.ht[0,0],&self.b1[0],&self.h2[0],self.b2)
    cdef double evaluate(self,Position* s,bint leaf,float* acc,size_t* start,int* count) except *:
        cdef double t,v
        cdef ControlEntry* entry
        cdef int n,i,k
        self.check();self.nodes+=1;count[0]=0
        if s.passes>=2:
            t=now();v=self.value(s,acc);self.value_seconds+=now()-t;return v
        entry=control_find(&self.cache,s,sizeof(Position),-1 if leaf else -2)
        if entry!=NULL:
            self.hits+=1;start[0]=entry.start;count[0]=entry.count;return entry.value
        if leaf:
            self.vcalls+=1;t=now();v=self.value(s,acc);self.value_seconds+=now()-t;self.check()
            entry=control_put(&self.cache,s,sizeof(Position),-1)
            if entry==NULL:raise MemoryError()
            entry.value=v;return v
        t=now()
        if self.first_policy:
            logits,v,qs=self.policy.infer(to_state(s))
            raw=logits.numpy();order=self.order(raw,min(self.width,len(raw)))
            n=len(order) if qs else 1
            if not control_moves(&self.cache,n):raise MemoryError()
            start[0]=self.cache.move_used;count[0]=n
            for i in range(n):self.cache.moves[start[0]+i]=self.move_ids[qs[order[i]].move] if qs else -1
            self.first_policy=False
        else:
            n=self.pack(s)
            v=self.native_policy.run(&self.board_features[0],&self.state_features[0],&self.features[0,0],&self.packed_cells[0,0],max(1,n),&self.native_logits[0])
            k=min(self.width,max(1,n))
            if not control_moves(&self.cache,k):raise MemoryError()
            start[0]=self.cache.move_used;count[0]=k
            self.native_order(&self.native_logits[0],max(1,n),k)
            for i in range(k):self.cache.moves[start[0]+i]=self.ids[self.rankbuf[i].index] if n else -1
        self.cache.move_used+=count[0]
        self.policy_seconds+=now()-t;self.pcalls+=1;self.check()
        entry=control_put(&self.cache,s,sizeof(Position),-2)
        if entry==NULL:raise MemoryError()
        entry.value=v;entry.start=start[0];entry.count=count[0];return v
    cdef void native_order(self,float* logits,int n,int width) except *:
        cdef int i,j,k,idx
        cdef RankItem temp
        cdef bint tie=False
        if self.control_mode==1 or width==n:
            for i in range(n):self.rankbuf[i].value=logits[i];self.rankbuf[i].index=i
            qsort(self.rankbuf,n,sizeof(RankItem),compare_rank)
            for i in range(1,n):
                if self.rankbuf[i].value==self.rankbuf[i-1].value:tie=True;break
        else:
            # Descending bounded insertion, every candidate inspected, no score omitted.
            for i in range(width):self.rankbuf[i].value=-INFINITY;self.rankbuf[i].index=-1
            for i in range(n):
                if logits[i]<self.rankbuf[width-1].value:continue
                j=width-1
                while j>0 and logits[i]>self.rankbuf[j-1].value:
                    self.rankbuf[j]=self.rankbuf[j-1];j-=1
                self.rankbuf[j].value=logits[i];self.rankbuf[j].index=i
            for i in range(1,width):
                if self.rankbuf[i].value==self.rankbuf[i-1].value:tie=True
            k=0
            for i in range(n):
                if logits[i]==self.rankbuf[width-1].value:k+=1
            if k>1:tie=True
        if tie:
            import torch
            self.rank_fallbacks+=1
            order=torch.from_numpy(np.asarray(<float[:n]>logits)).argsort(descending=True).cpu().tolist()[:width]
            for i in range(width):self.rankbuf[i].index=order[i];self.rankbuf[i].value=logits[order[i]]
    def __dealloc__(self):
        if self.rankbuf!=NULL:free(self.rankbuf)
        control_free(&self.cache)
    cdef object order(self,float[::1] logits,int width):
        if width==0:return []
        self.native_order(&logits[0],logits.shape[0],width)
        return [self.rankbuf[i].index for i in range(width)]
    def rank(self,float[::1] logits,int width=8):
        if width<0 or width>len(logits) or len(logits)>len(PLACEMENTS):raise ValueError('rank dimensions')
        if not np.isfinite(np.asarray(logits)).all():raise ValueError('rank requires finite logits')
        return self.order(logits,width)
    cdef double visit(self,Position* s,float* acc,int d,double alpha,double beta) except *:
        cdef double a0=alpha,b0=beta,v,q,t
        cdef int move,i,count=0
        cdef size_t start=0
        cdef ControlEntry* entry
        cdef Position child
        cdef float out[128]
        self.visits+=1;self.visited=max(self.visited,self.iteration-d);self.check()
        entry=control_find(&self.cache,s,sizeof(Position),d)
        if entry!=NULL:
            v=entry.value;self.hits+=1
            if entry.flag==0:return v
            if entry.flag==1 and v>=beta:return v
            if entry.flag==-1 and v<=alpha:return v
        v=self.evaluate(s,d==0,acc,&start,&count)
        if d and s.passes<2:
            v=-INFINITY
            for i in range(count):
                move=self.cache.moves[start+i]
                t=now();self.descend(s,move,acc,&child,out);self.acc_seconds+=now()-t
                q=-self.visit(&child,out,d-1,-beta,-alpha)
                v=max(v,q);alpha=max(alpha,v)
                if alpha>=beta:self.cutoffs+=1;break
        entry=control_put(&self.cache,s,sizeof(Position),d)
        if entry==NULL:raise MemoryError()
        entry.value=v;entry.flag=-1 if v<=a0 else 1 if v>=b0 else 0;return v
    def act(self,s,rng):
        cdef Position z,child
        cdef float acc[128]
        cdef float out[128]
        cdef double start=now(),t,q
        cdef int d,move,selected_id,rootcount=0
        cdef size_t rootstart=0
        self.first_policy=True;self.rank_fallbacks=0
        self.policy.cache=None;self.deadline=start+self.budget/1000;control_clear(&self.cache);self.nodes=0;self.visits=0;self.hits=0;self.cutoffs=0;self.pcalls=0;self.vcalls=0;self.visited=0;self.policy_seconds=0;self.value_seconds=0;self.acc_seconds=0
        from_state(s,&z);t=now();self.full(&z,acc);self.acc_seconds+=now()-t
        t=now();selected=self.policy.act(s,rng);self.policy_seconds+=now()-t;selected_id=-1 if selected is None else self.move_ids[selected]
        self.stats={'depth':0,'stages':[],'fallback':True,'forced_pass':selected is None}
        if selected is not None:
            try:
                self.evaluate(&z,False,acc,&rootstart,&rootcount)
                roots=[self.cache.moves[rootstart+i] for i in range(rootcount)]
                if selected_id not in roots:
                    roots[len(roots)-1]=selected_id;self.cache.moves[rootstart+rootcount-1]=selected_id
                self.stats['root_moves']=[[PLACEMENTS[m].move.piece,PLACEMENTS[m].move.orientation,PLACEMENTS[m].move.row,PLACEMENTS[m].move.col] if m>=0 else None for m in roots];self.stats['root_width']=len(roots);self.stats['internal_width']=self.width
                for d in range(2,self.maxdepth+1,2):
                    self.iteration=d;scores=[]
                    for move in roots:
                        t=now();self.descend(&z,move,acc,&child,out);self.acc_seconds+=now()-t
                        scores.append(-self.visit(&child,out,d-1,-INFINITY,INFINITY))
                    self.check();selected_id=roots[max(range(len(roots)),key=scores.__getitem__)];self.stats.update(depth=d,root_scores=scores,fallback=False,completed_visited_max_ply=self.visited);self.stats['stages'].append(d)
            except TimeoutError:pass
        selected=None if selected_id<0 else PLACEMENTS[selected_id].move
        self.stats.update(nodes=self.nodes,visits=self.visits,visited_max_ply=self.visited,cache_hits=self.hits,cutoffs=self.cutoffs,nn_policy_calls=self.pcalls,nn_value_calls=self.vcalls,policy_seconds=self.policy_seconds,value_seconds=self.value_seconds,accumulator_seconds=self.acc_seconds,elapsed_ms=(now()-start)*1000,selected_move=None if selected is None else [selected.piece,selected.orientation,selected.row,selected.col])
        self.stats.update(native_cache_bytes=control_bytes(&self.cache),native_cache_entries=self.cache.used,native_move_count=self.cache.move_used,native_cache_probes=self.cache.probes)
        return selected
    def probe(self,s,move=None,int repeats=1):
        """One Python boundary around repeated native refresh/transition/head; no search."""
        cdef Position z,c
        cdef float acc[128]
        cdef float out[128]
        cdef int i,mid=-1 if move is None else self.move_ids[move]
        cdef double start,trefresh,tdelta,v=0
        if s.done:raise ValueError("probe transition requires nonterminal state")
        from_state(s,&z);start=now()
        for i in range(repeats):self.full(&z,acc);v+=self.value(&z,acc)
        trefresh=now()-start;start=now()
        for i in range(repeats):self.descend(&z,mid,acc,&c,out);v+=self.value(&c,out)
        tdelta=now()-start
        return {'refresh_head_seconds':trefresh,'delta_head_seconds':tdelta,'checksum':v,'child':to_state(&c),'accumulator':np.asarray([out[i] for i in range(128)],np.float32),'value':self.value(&c,out)}

    def packed_observation(self,s):
        cdef Position z
        from_state(s,&z)
        n=self.pack(&z)
        qs=[PLACEMENTS[self.ids[i]] for i in range(n)]
        count=max(1,n)
        return (self.obs_arrays[0][:self.policy.agent.channels],self.obs_arrays[1],self.obs_arrays[2][:count],self.obs_arrays[3][:count]),qs
    cdef int pack(self,Position* z) except -1:
        cdef uint64_t fronts[8]
        cdef uint64_t edges[8]
        cdef uint64_t ctx[20]
        cdef int p,i,j,r,c,rr,cc,dr,dc,n,side
        cdef uint64_t occupied
        cdef int word,bit
        cdef int own[2]
        cdef int fc[2]
        if z.passes>=2:raise ValueError('terminal has no policy')
        memset(fronts,0,sizeof(fronts));memset(edges,0,sizeof(edges));memset(&self.board_features[0],0,6*196)
        for p in range(2):
            own[p]=0;fc[p]=0
            if self.integration_mode>=3:
                for word in range(4):
                    occupied=z.board[p*4+word]
                    while occupied:
                        bit=__builtin_ctzll(occupied);occupied&=occupied-1;i=word*64+bit;own[p]+=1
                        for j in range(4):
                            fronts[p*4+j]|=self.neighbors[i,0,j]
                            edges[p*4+j]|=self.neighbors[i,1,j]
            else:
                for i in range(196):
                    if not(z.board[p*4+i//64]&((<uint64_t>1)<<(i%64))):continue
                    own[p]+=1;r=i//14;c=i%14
                    for dr in range(-1,2):
                        for dc in range(-1,2):
                            rr=r+dr;cc=c+dc
                            if rr<0 or rr>=14 or cc<0 or cc>=14 or (dr==0 and dc==0):continue
                            j=rr*14+cc
                            if dr!=0 and dc!=0:fronts[p*4+j//64]|=(<uint64_t>1)<<(j%64)
                            else:edges[p*4+j//64]|=(<uint64_t>1)<<(j%64)
            if own[p]==0:
                i=60 if p==0 else 135;fronts[p*4+i//64]|=(<uint64_t>1)<<(i%64)
            for j in range(4):fronts[p*4+j]&=~(z.board[j]|z.board[4+j]|edges[p*4+j])
        for side in range(2):
            p=z.turn if side==0 else 1-z.turn
            for i in range(196):
                self.board_features[side*196+i]=1 if z.board[p*4+i//64]&((<uint64_t>1)<<(i%64)) else 0
                if fronts[p*4+i//64]&((<uint64_t>1)<<(i%64)):self.board_features[(side+2)*196+i]=1;fc[p]+=1
            self.board_features[(side+4)*196+(60 if p==0 else 135)]=1
            for i in range(21):self.state_features[side*21+i]=1 if z.remaining[p]&((<uint32_t>1)<<i) else 0
        p=z.turn
        self.state_features[42]=own[p]/89.0;self.state_features[43]=own[1-p]/89.0;self.state_features[44]=fc[p]/40.0;self.state_features[45]=fc[1-p]/40.0;self.state_features[46]=self.score(z,p)/89.0;self.state_features[47]=self.score(z,1-p)/89.0;self.state_features[48]=z.passes/2.0
        for j in range(4):ctx[j]=z.board[p*4+j];ctx[4+j]=z.board[(1-p)*4+j];ctx[8+j]=fronts[p*4+j];ctx[12+j]=fronts[(1-p)*4+j];ctx[16+j]=edges[p*4+j]
        if self.integration_mode>=4:
            n=ppo_scan_grouped(ctx,z.remaining[p],self.offsets,&self.all_geometry[0,0],&self.piece[0],&self.fixed[p,0,0],&self.ids[0],&self.features[0,0],1)
        else:
            n=ppo_scan(ctx,z.remaining[p],self.piece.shape[0],&self.all_geometry[0,0],&self.piece[0],&self.fixed[p,0,0],&self.ids[0],&self.features[0,0],1)
        for i in range(n):
            for j in range(5):self.packed_cells[i,j]=self.all_cells[self.ids[i],j]
        if n==0:
            memset(&self.features[0,0],0,39*sizeof(float))
            for j in range(5):self.packed_cells[0,j]=196
        return n
    def evaluate_state(self,s):
        cdef Position z
        cdef float acc[128]
        from_state(s,&z);self.full(&z,acc)
        return self.value(&z,acc)
    def transition(self,s,move,float[::1] accumulator):
        cdef Position z,c
        cdef float out[128]
        cdef int mid=-1 if move is None else self.move_ids[move]
        from .engine import is_legal
        if len(accumulator)!=128 or s.done or not is_legal(s,move):raise ValueError('invalid transition')
        from_state(s,&z);self.descend(&z,mid,&accumulator[0],&c,out)
        return to_state(&c),np.asarray([out[i] for i in range(128)],np.float32),self.value(&c,out)
    def kernel(self,s,move,float[::1] accumulator,int mode):
        """One boundary: full refresh+head (0), or state transition+delta+head (1)."""
        cdef Position z,c
        cdef float out[128]
        cdef int mid=-1 if move is None else self.move_ids[move]
        if len(accumulator)!=128:raise ValueError('accumulator width')
        from_state(s,&z)
        if mode==0:self.full(&z,out);return self.value(&z,out)
        if mode!=1 or s.done:raise ValueError('invalid mode or terminal transition')
        self.descend(&z,mid,&accumulator[0],&c,out);return self.value(&c,out)
