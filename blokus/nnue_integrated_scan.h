/* Ordered all-placement scan and exact float32 candidate packing.
   No fast-math, RNG, state cache, or mutable global data. */
#include <stdint.h>
#include <stddef.h>
#include <string.h>
static int grouped_pc(uint64_t x) { return __builtin_popcountll(x); }
static int ppo_scan_grouped(const uint64_t *ctx, uint32_t remaining, const int32_t *offsets,
 const uint64_t *geometry, const int32_t *pieces, const float *fixed,
 int32_t *ids, float *out, int pack) {
 int fc=0,own=0,other=0,n=0,rc=__builtin_popcount(remaining);
 for(int w=0;w<4;w++){own+=grouped_pc(ctx[w]);other+=grouped_pc(ctx[4+w]);fc+=grouped_pc(ctx[8+w]);}
 for(int p=0;p<21;p++) {
  if(!(remaining & (1u<<p)))continue;
  for(int i=offsets[p];i<offsets[p+1];i++) {
  const uint64_t *bits=geometry+12*i,*edges=bits+4,*corners=bits+8;
  int touch=0,blocked=0;
  for(int w=0;w<4;w++){
   blocked|=(bits[w]&(ctx[w]|ctx[4+w]|ctx[16+w]))!=0;
   touch|=(bits[w]&ctx[8+w])!=0;
  }
  if(blocked||!touch)continue;
  ids[n]=i;
  if(pack){
   float *x=out+39*n;memcpy(x,fixed+39*i,39*sizeof(float));
   int nf=0,cover=0,edgefront=0,cornerempty=0,edgeother=0;
   for(int w=0;w<4;w++){
    uint64_t occ=ctx[w]|ctx[4+w];
    nf+=grouped_pc((ctx[8+w]|corners[w])&~(occ|bits[w]|ctx[16+w]|edges[w]));
    cover+=grouped_pc(bits[w]&ctx[12+w]);edgefront+=grouped_pc(edges[w]&ctx[12+w]);
    cornerempty+=grouped_pc(corners[w]&~occ&~bits[w]);edgeother+=grouped_pc(edges[w]&ctx[4+w]);
   }
   x[1]=(float)((nf-fc)/10.0);x[2]=(float)(cover/5.0);x[5]=(float)(edgefront/10.0);
   x[6]=(float)(nf/40.0);x[7]=(float)(cornerempty/20.0);x[9]=(float)(rc/21.0);
   x[10]=(float)((own-other)/89.0);x[11]=(float)(edgeother/10.0);
  }
  n++;
 }
 }
 return n;
}
