#define FULL 0xffffffffu
__device__ __forceinline__ float uh2f(unsigned short h){unsigned s=(h>>15)&1u,e=(h>>10)&31u,m=h&1023u;float v;if(e==0)v=ldexpf((float)m,-24);else v=ldexpf((float)(m|1024u),(int)e-25);return s?-v:v;}
/* U4/U6/U8 pack layout (u_pack.h): group = 16*BITS bytes, codes offset by 2^(BITS-1); lane j of 8 decodes weights 16j..16j+15 */
template<int BITS> __device__ __forceinline__ void udec(const unsigned char*__restrict__ gp,float*c){
 if(BITS==8){int4 v=*(const int4*)gp;const unsigned char*p=(const unsigned char*)&v;
  #pragma unroll
  for(int i=0;i<16;i++)c[i]=(float)((int)p[i]-128);}
 else if(BITS==4){uint2 v=*(const uint2*)gp;const unsigned char*p=(const unsigned char*)&v;
  #pragma unroll
  for(int i=0;i<8;i++){c[2*i]=(float)((int)(p[i]&15u)-8);c[2*i+1]=(float)((int)(p[i]>>4)-8);}}
 else{const unsigned*q=(const unsigned*)gp;unsigned long long lo=(unsigned long long)q[0]|((unsigned long long)q[1]<<32);unsigned hi=q[2];
  #pragma unroll
  for(int i=0;i<16;i++){int b=6*i;unsigned v;if(b+6<=64)v=(unsigned)(lo>>b)&63u;else if(b>=64)v=(hi>>(b-64))&63u;else v=((unsigned)(lo>>b)|(hi<<(64-b)))&63u;c[i]=(float)((int)v-32);}}
}
template<int B,int BITS> __device__ __forceinline__ void ubody(const unsigned char*__restrict__ W,const unsigned short*__restrict__ S,const float*__restrict__ X,int N,int NG,int K,float*__restrict__ Y){
 int row=(blockIdx.x*blockDim.x+threadIdx.x)>>5,lane=threadIdx.x&31;if(row>=N)return;
 const int GB=16*BITS;const unsigned char*wr=W+(size_t)row*NG*GB;float acc[B];
 #pragma unroll
 for(int b=0;b<B;b++)acc[b]=0.f;
 for(int g0=0;g0<NG;g0+=4){int g=g0+(lane>>3),j=lane&7;float s[B];
  #pragma unroll
  for(int b=0;b<B;b++)s[b]=0.f;
  int k0=g*128+j*16;
  if(g<NG&&k0<K){float c[16];udec<BITS>(wr+(size_t)g*GB+j*2*BITS,c);
   #pragma unroll
   for(int b=0;b<B;b++){const float4*xp=(const float4*)(X+(size_t)b*K+k0);float t=0.f;
    #pragma unroll
    for(int q=0;q<4;q++){float4 xv=xp[q];t=t+c[4*q]*xv.x;t=t+c[4*q+1]*xv.y;t=t+c[4*q+2]*xv.z;t=t+c[4*q+3]*xv.w;}
    s[b]=t;}}
  #pragma unroll
  for(int b=0;b<B;b++){float t=s[b];t=t+__shfl_xor_sync(FULL,t,1);t=t+__shfl_xor_sync(FULL,t,2);t=t+__shfl_xor_sync(FULL,t,4);s[b]=t;}
  if(j==0&&g<NG){float sc=uh2f(S[(size_t)row*NG+g]);
   #pragma unroll
   for(int b=0;b<B;b++)acc[b]=acc[b]+sc*s[b];}}
 #pragma unroll
 for(int b=0;b<B;b++){float t0=__shfl_sync(FULL,acc[b],0),t1=__shfl_sync(FULL,acc[b],8),t2=__shfl_sync(FULL,acc[b],16),t3=__shfl_sync(FULL,acc[b],24);if(lane==0)Y[(size_t)b*N+row]=(t0+t1)+(t2+t3);}}
#define UK(B,BITS) extern "C" __global__ void k_u##BITS##_b##B(const unsigned char*W,const unsigned short*S,const float*X,int N,int NG,int K,float*Y){ubody<B,BITS>(W,S,X,N,NG,K,Y);}
UK(1,8) UK(2,8) UK(3,8) UK(4,8) UK(5,8) UK(6,8) UK(7,8) UK(8,8)
UK(1,6) UK(2,6) UK(3,6) UK(4,6) UK(5,6) UK(6,6) UK(7,6) UK(8,6)
UK(1,4) UK(2,4) UK(3,4) UK(4,4) UK(5,4) UK(6,4) UK(7,4) UK(8,4)
/* dense control: fp32 GEMV on the expanded matrix, one warp per row, fixed order */
extern "C" __global__ void k_dense(const float*W,const float*X,int N,int K,int B,float*Y){int row=(blockIdx.x*blockDim.x+threadIdx.x)>>5,lane=threadIdx.x&31;if(row>=N)return;
 for(int b=0;b<B;b++){float t=0.f;for(int k=lane;k<K;k+=32)t=t+W[(size_t)row*K+k]*X[(size_t)b*K+k];
  for(int o=16;o>0;o>>=1)t=t+__shfl_xor_sync(FULL,t,o);if(lane==0)Y[(size_t)b*N+row]=t;}}
