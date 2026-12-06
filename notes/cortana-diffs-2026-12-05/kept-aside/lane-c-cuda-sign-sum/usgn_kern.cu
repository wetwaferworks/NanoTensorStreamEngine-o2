/* usgn_kern.cu - the sign-sum decomposition for the U8 pack layout on the CUDA DTC lane (scratch, Lane C).
 * U8 code c = q + 128 = 2j + s. Per activation x_k: x_k * q = TB[k][j] + s * x_k, TB[k][j] = x_k * (2j - 128).
 * The table lives in global memory (K x 128 floats per vector) because one 128-activation group alone needs 64 KiB for
 * TB, and every block would have to rebuild it. QN holds nibble partial sums of x (16 per 4 activations), so the 16
 * low bits a lane owns cost 4 lookups. Warp layout, group order and the final reduction match k_u8_b<B> in ukern2.cu. */
#define FULL 0xffffffffu
__device__ __forceinline__ float uh2f(unsigned short h){unsigned s=(h>>15)&1u,e=(h>>10)&31u,m=h&1023u;float v;if(e==0)v=ldexpf((float)m,-24);else v=ldexpf((float)(m|1024u),(int)e-25);return s?-v:v;}
extern "C" __global__ void k_sgn_tab(const float*X,int K,int B,float*TB,float*QN){
 long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;int K4=(K+3)/4;
 long long n=(long long)B*K*128;if(i<n){int b=(int)(i/((long long)K*128));long long r=i-(long long)b*K*128;int k=(int)(r>>7),j=(int)(r&127);TB[i]=X[(size_t)b*K+k]*(float)(2*j-128);}
 long long nq=(long long)B*K4*16;if(i<nq){int b=(int)(i/((long long)K4*16));long long r=i-(long long)b*K4*16;int q=(int)(r>>4),m=(int)(r&15);float s=0.f;
  for(int t=0;t<4;t++)if((m>>t)&1){int k=4*q+t;if(k<K)s=s+X[(size_t)b*K+k];}QN[i]=s;}}
template<int B> __device__ __forceinline__ void sbody(const unsigned char*__restrict__ W,const unsigned short*__restrict__ S,const float*__restrict__ TB,const float*__restrict__ QN,int N,int NG,int K,float*__restrict__ Y){
 int row=(blockIdx.x*blockDim.x+threadIdx.x)>>5,lane=threadIdx.x&31;if(row>=N)return;
 const unsigned char*wr=W+(size_t)row*NG*128;int K4=(K+3)/4;float acc[B];
 #pragma unroll
 for(int b=0;b<B;b++)acc[b]=0.f;
 for(int g0=0;g0<NG;g0+=4){int g=g0+(lane>>3),j=lane&7;float s[B];
  #pragma unroll
  for(int b=0;b<B;b++)s[b]=0.f;
  int k0=g*128+j*16;
  if(g<NG&&k0<K){int4 v=*(const int4*)(wr+(size_t)g*128+j*16);const unsigned char*p=(const unsigned char*)&v;unsigned m=0;float t[B];
   #pragma unroll
   for(int b=0;b<B;b++)t[b]=0.f;
   #pragma unroll
   for(int i=0;i<16;i++){unsigned c=p[i];m|=(c&1u)<<i;
    #pragma unroll
    for(int b=0;b<B;b++)t[b]=t[b]+TB[((size_t)b*K+k0+i)*128+(c>>1)];}
   #pragma unroll
   for(int b=0;b<B;b++){const float*q=QN+((size_t)b*K4+(k0>>2))*16;float lo=((q[m&15u]+q[16+((m>>4)&15u)])+q[32+((m>>8)&15u)])+q[48+(m>>12)];s[b]=t[b]+lo;}}
  #pragma unroll
  for(int b=0;b<B;b++){float t=s[b];t=t+__shfl_xor_sync(FULL,t,1);t=t+__shfl_xor_sync(FULL,t,2);t=t+__shfl_xor_sync(FULL,t,4);s[b]=t;}
  if(j==0&&g<NG){float sc=uh2f(S[(size_t)row*NG+g]);
   #pragma unroll
   for(int b=0;b<B;b++)acc[b]=acc[b]+sc*s[b];}}
 #pragma unroll
 for(int b=0;b<B;b++){float t0=__shfl_sync(FULL,acc[b],0),t1=__shfl_sync(FULL,acc[b],8),t2=__shfl_sync(FULL,acc[b],16),t3=__shfl_sync(FULL,acc[b],24);if(lane==0)Y[(size_t)b*N+row]=(t0+t1)+(t2+t3);}}
#define SK(B) extern "C" __global__ void k_sgn8_b##B(const unsigned char*W,const unsigned short*S,const float*TB,const float*QN,int N,int NG,int K,float*Y){sbody<B>(W,S,TB,QN,N,NG,K,Y);}
SK(1) SK(2) SK(3) SK(4) SK(5) SK(6) SK(7) SK(8)
