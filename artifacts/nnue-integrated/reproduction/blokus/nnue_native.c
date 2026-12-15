#include <stdint.h>
// No fast-math: float32 additions in explicit order; host SIMD across outputs.
void nnue_full(const float *w,const float *bias,const int32_t *ids,int n,float *out){
 for(int j=0;j<128;j++) out[j]=0;
 for(int i=0;i<n;i++)for(int j=0;j<128;j++)out[j]+=w[ids[i]*128+j];
 for(int j=0;j<128;j++)out[j]+=bias[j];
}
void nnue_delta(const float *w,const float *acc,const int32_t *ids,const int32_t *sign,int n,float *out){
 for(int j=0;j<128;j++)out[j]=acc[j];
 for(int i=0;i<n;i++)for(int j=0;j<128;j++)out[j]+=sign[i]*w[ids[i]*128+j];
}
float nnue_head(const float *acc,const float *w,const float *b,const float *last,float lastb){
 float h[32];for(int j=0;j<32;j++)h[j]=0;
 for(int i=0;i<128;i++){float x=acc[i]<0?0:acc[i]>1?1:acc[i];for(int j=0;j<32;j++)h[j]+=x*w[i*32+j];}
 float v=0;for(int j=0;j<32;j++){float x=h[j]+b[j];v+=(x>0?x:0)*last[j];}return v+lastb;
}
void nnue_qfull(const int16_t *w,const int32_t *bias,const int32_t *ids,int n,int32_t *out){
 for(int j=0;j<128;j++)out[j]=bias[j];
 for(int i=0;i<n;i++)for(int j=0;j<128;j++)out[j]+=w[ids[i]*128+j];
}
void nnue_qdelta(const int16_t *w,const int32_t *acc,const int32_t *ids,const int32_t *sign,int n,int32_t *out){
 for(int j=0;j<128;j++)out[j]=acc[j];
 for(int i=0;i<n;i++)for(int j=0;j<128;j++)out[j]+=sign[i]*w[ids[i]*128+j];
}
double nnue_qhead(const int32_t *acc,const int16_t *w,const int64_t *b,const int16_t *last,int64_t lastb){
 int64_t h[32];for(int j=0;j<32;j++)h[j]=b[j];
 for(int i=0;i<128;i++){int32_t x=acc[i]<0?0:acc[i]>4096?4096:acc[i];for(int j=0;j<32;j++)h[j]+=(int64_t)x*w[i*32+j];}
 int64_t v=lastb;for(int j=0;j<32;j++)v+=(h[j]>0?h[j]:0)*last[j];return (double)v/68719476736.0;
}
