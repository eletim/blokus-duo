/* Output-channel SIMD only: each lane retains the original input accumulation order. */
#include <string.h>
typedef float control_v8 __attribute__((vector_size(32)));
static void control_dense32(const float *restrict input,const float *restrict w,const float *restrict bias,float *restrict out,int n){
 control_v8 a[4];for(int j=0;j<4;j++)memcpy(a+j,bias+j*8,32);
 for(int i=0;i<n;i++){control_v8 x={input[i],input[i],input[i],input[i],input[i],input[i],input[i],input[i]};for(int j=0;j<4;j++){control_v8 v;memcpy(&v,w+i*32+j*8,32);a[j]=a[j]+x*v;}}
 for(int j=0;j<4;j++)memcpy(out+j*8,a+j,32);
}
static void control_dense64(const float *restrict input,const float *restrict w,const float *restrict bias,float *restrict out,int n){
 control_v8 a[8];for(int j=0;j<8;j++)memcpy(a+j,bias+j*8,32);
 for(int i=0;i<n;i++){control_v8 x={input[i],input[i],input[i],input[i],input[i],input[i],input[i],input[i]};for(int j=0;j<8;j++){control_v8 v;memcpy(&v,w+i*64+j*8,32);a[j]=a[j]+x*v;}}
 for(int j=0;j<8;j++)memcpy(out+j*8,a+j,32);
}
