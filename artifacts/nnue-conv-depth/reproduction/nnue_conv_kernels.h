/* Independent fixed-policy convolution layouts. No FMA/reassociation. */
#include <immintrin.h>
#include <string.h>
static void policy_conv_output(const float *pad,int channels,const float *w,const float *bias,float *out) {
 for(int y=0;y<14;y++) for(int x=0;x<14;x++) {
  __m256 h=_mm256_loadu_ps(bias);
  for(int c=0;c<channels;c++) for(int dy=0;dy<3;dy++) for(int dx=0;dx<3;dx++) {
   __m256 v=_mm256_set1_ps(pad[c*384+(y+dy)*24+x+dx]);
   h=_mm256_add_ps(h,_mm256_mul_ps(v,_mm256_loadu_ps(w+(c*9+dy*3+dx)*8)));
  }
  h=_mm256_max_ps(h,_mm256_setzero_ps());float a[8];_mm256_storeu_ps(a,h);
  for(int o=0;o<8;o++)out[o*196+y*14+x]=a[o];
 }
}
static void policy_conv_spatial(const float *pad,int channels,const float *w,const float *bias,float *out) {
 for(int o=0;o<8;o++) for(int y=0;y<14;y++) for(int x=0;x<14;x+=8) {
  __m256 h=_mm256_set1_ps(bias[o]);
  for(int c=0;c<channels;c++) for(int dy=0;dy<3;dy++) for(int dx=0;dx<3;dx++) {
   __m256 v=_mm256_loadu_ps(pad+c*384+(y+dy)*24+x+dx);
   h=_mm256_add_ps(h,_mm256_mul_ps(v,_mm256_set1_ps(w[(c*9+dy*3+dx)*8+o])));
  }
  h=_mm256_max_ps(h,_mm256_setzero_ps());float a[8];_mm256_storeu_ps(a,h);
  for(int j=0;j<8 && x+j<14;j++)out[o*196+y*14+x+j]=a[j];
 }
}
static void policy_conv_layers(const unsigned char *board,int channels,const float *w1,const float *b1,const float *w2,const float *b2,float *out,int variant) {
 float pad[8*384]={0};float first[8*196];
 for(int c=0;c<channels;c++) for(int y=0;y<14;y++) for(int x=0;x<14;x++)pad[c*384+(y+1)*24+x+1]=(float)board[c*196+y*14+x];
 if(variant==0)policy_conv_output(pad,channels,w1,b1,first);else policy_conv_spatial(pad,channels,w1,b1,first);
 memset(pad,0,sizeof(pad));
 for(int c=0;c<8;c++) for(int y=0;y<14;y++)for(int x=0;x<14;x++)pad[c*384+(y+1)*24+x+1]=first[c*196+y*14+x];
 if(variant==0)policy_conv_output(pad,8,w2,b2,out);else policy_conv_spatial(pad,8,w2,b2,out);
}
