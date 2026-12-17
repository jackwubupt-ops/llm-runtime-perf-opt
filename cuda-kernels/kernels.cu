// Contiguous FP32, row-major. Launch row blocks with exactly 256 threads.
#define ENTRY extern "C" __global__ void
#define DEV __device__ __forceinline__
#define ARGS const float* __restrict__ x,const float* __restrict__ b,const float* __restrict__ w,float* __restrict__ y,int m,int n
template<bool Max> DEV float merge(float a,float b){return Max? fmaxf(a,b):a+b;}
template<bool Max> DEV float warp(float v){
 #pragma unroll
 for(int k=16;k;k>>=1)v=merge<Max>(v,__shfl_xor_sync(0xffffffff,v,k));
 return v;
}
template<bool Max> DEV float reduce(float v,float* buf){
 int t=threadIdx.x;
 v=warp<Max>(v);
 if(!(t%32))buf[t/32]=v;
 __syncthreads();
 // Use a separate scratch array for each reduction in a block.
 return warp<Max>(t%32<8?buf[t%32]:(Max?-3.402823466e38f:0.f));
}
enum Kind{SUM,MAXIMUM,MV,RMS,LAYER,SOFT,RES};
template<int op,bool cached> DEV void row(ARGS){
 int i=blockIdx.x,t=threadIdx.x,o=i*n;
 __shared__ float s[8],s2[8];
 float v=(op==MAXIMUM||op==SOFT)?-3.402823466e38f:0.f;
 // Cached version: exactly 4096 elements, 4 vector loads per thread.
 float vals[16];
 if constexpr(cached){
   #pragma unroll
   for(int j=0;j<4;j++){
     int a=o+4*(t+j*256);
     float4 f=*(const float4*)(x+a);
     float4 h=make_float4(0,0,0,0);
     if constexpr(op==RES)h=*(const float4*)(b+a);
     vals[4*j]=f.x+h.x;vals[4*j+1]=f.y+h.y;
     vals[4*j+2]=f.z+h.z;vals[4*j+3]=f.w+h.w;
   }
   #pragma unroll
   for(int j=0;j<16;j++){
     float a=vals[j];v=merge<op==SOFT>(v,(op==SOFT||op==LAYER)?a:a*a);
   }
 }else{
   for(int j=t;j<n;j+=256){
     float a=x[o+j]; if(op==RES)a+=b[o+j];
     if(op==MV)a*=w[j];
     if(op==RMS||op==RES)a*=a;
     v=merge<op==MAXIMUM||op==SOFT>(v,a);
   }
 }
 v=reduce<op==MAXIMUM||op==SOFT>(v,s);
 if constexpr(op<=MV){if(!t)y[i]=v;return;}
 float mean=0,scale;
 if constexpr(op==SOFT||op==LAYER){
   mean=op==SOFT?v:v/n;
   float total=0;
   if constexpr(cached){
     #pragma unroll
     for(int j=0;j<16;j++){vals[j]=op==SOFT?__expf(vals[j]-mean):vals[j]-mean;total+=op==SOFT?vals[j]:vals[j]*vals[j];}
   }else{
     for(int j=t;j<n;j+=256){float z=x[o+j]-mean;total+=op==SOFT?__expf(z):z*z;}
   }
   v=reduce<false>(total,s2);
 }
 scale=op==SOFT?1.f/v:rsqrtf(v/n+1.e-5f);
 if constexpr(cached){
   #pragma unroll
   for(int j=0;j<4;j++){
     int a=4*(t+j*256);
     float4 g=make_float4(1,1,1,1);
     if constexpr(op!=SOFT)g=*(const float4*)(w+a);
     float4 out=make_float4(vals[j*4]*scale*g.x,vals[j*4+1]*scale*g.y,
                                   vals[j*4+2]*scale*g.z,vals[j*4+3]*scale*g.w);
     if constexpr(op==LAYER){float4 bias=*(const float4*)(b+a);out.x+=bias.x;out.y+=bias.y;out.z+=bias.z;out.w+=bias.w;}
     *(float4*)(y+o+a)=out;
   }
 }else{
   for(int j=t;j<n;j+=256){
     float a=x[o+j]; if(op==RES)a+=b[o+j];
     y[o+j]=op==SOFT?__expf(a-mean)*scale:(a-mean)*scale*w[j]+(op==LAYER?b[j]:0.f);
   }
 }
}
#define ROW(name,k,c) ENTRY name(ARGS){row<k,c>(x,b,w,y,m,n);}
ROW(sum_row,SUM,false)
ROW(max_row,MAXIMUM,false)
ROW(gemv,MV,false)
ROW(rms,RMS,false)
ROW(layer,LAYER,false)
ROW(softmax,SOFT,false)
ROW(add_rms,RES,false)
ROW(layer4,LAYER,true)
ROW(rms4,RMS,true)
ROW(add_rms4,RES,true)
ROW(softmax4,SOFT,true)
ENTRY rms_serial(ARGS){
 int i=blockIdx.x*256+threadIdx.x;
 if(i>=m)return;
 float v=0;
 for(int j=0;j<n;j++)v+=x[i*n+j]*x[i*n+j];
 float scale=rsqrtf(v/n+1e-5f);
 for(int j=0;j<n;j++)y[i*n+j]=x[i*n+j]*scale*w[j];
}
DEV float gel(float a){return a*0.5f*(1.f+erff(a*0.70710678118f));}
DEV float sil(float a){return a/(1.f+__expf(-a));}
#define MAP(name,expr) ENTRY name(ARGS){int i=blockIdx.x*256+threadIdx.x;if(i<m*n){float a=x[i];y[i]=(expr);}}
MAP(gelu,gel(a))
MAP(silu,sil(a))
MAP(bias_gelu,gel(a+w[i%n]))
MAP(silu_mul,sil(a)*b[i])
MAP(copy_fp32,a)

// Square FC (Y=XW, no bias). Generic, shared-tile, register-tile variants.
ENTRY mm0(ARGS){
 int i=blockIdx.y*16+threadIdx.y,j=blockIdx.x*16+threadIdx.x;
 if(i>=m||j>=n)return;
 float z=0;
 for(int k=0;k<n;k++)z+=x[i*n+k]*b[k*n+j];
 y[i*n+j]=z;
}
ENTRY mm16(ARGS){
 __shared__ float A[16][16],B[16][16];
 int u=threadIdx.y,v=threadIdx.x,i=blockIdx.y*16+u,j=blockIdx.x*16+v;
 float z=0;
 for(int a=0;a<n;a+=16){
   A[u][v]=i<m&&a+v<n?x[i*n+a+v]:0;
   B[u][v]=j<n&&a+u<n?b[(a+u)*n+j]:0;
   __syncthreads();
   #pragma unroll
   for(int k=0;k<16;k++)z+=A[u][k]*B[k][v];
   __syncthreads();
 }
 if(i<m&&j<n)y[i*n+j]=z;
}
// Grid (N/128,M/128), block 16x16. M,N multiples of 128.
ENTRY mm128(ARGS){
 __shared__ float A[8][128],B[8][128];
 int u=threadIdx.y,v=threadIdx.x,t=u*16+v;
 int r=blockIdx.y*128,c=blockIdx.x*128;
 float z[8][8]={};
 for(int a=0;a<n;a+=8){
   float4 av=*(const float4*)(x+(r+t/2)*n+a+4*(t%2));
   float4 bv=*(const float4*)(b+(a+t/32)*n+c+t%32*4);
   A[t%2*4][t/2]=av.x; A[t%2*4+1][t/2]=av.y;
   A[t%2*4+2][t/2]=av.z; A[t%2*4+3][t/2]=av.w;
   *(float4*)&B[t/32][t%32*4]=bv;
   __syncthreads();
   #pragma unroll
   for(int k=0;k<8;k++){
     float aa[8],bb[8];
     #pragma unroll
     for(int d=0;d<8;d++){
       aa[d]=A[k][u*4+d%4+(d/4)*64];
       bb[d]=B[k][v*4+d%4+(d/4)*64];
     }
     #pragma unroll
     for(int i=0;i<8;i++){
       #pragma unroll
       for(int j=0;j<8;j++)z[i][j]+=aa[i]*bb[j];
     }
   }
   __syncthreads();
 }
 #pragma unroll
 for(int i=0;i<8;i++){
   int start=(r+u*4+i%4+i/4*64)*n+c+v*4;
   #pragma unroll
   for(int j=0;j<8;j+=4)
     *(float4*)(y+start+j*16)=make_float4(z[i][j],z[i][j+1],z[i][j+2],z[i][j+3]);
 }
}
// Dense FP16 inputs: X[M,K], W[N,K]; accumulate & store FP32, K=N.
// 128x128 CTA, 4 warps of 64x64. Swizzled CTAs require N divisible by 512.
DEV unsigned smem_addr(void* a){return (unsigned)__cvta_generic_to_shared(a);}
DEV void frag(unsigned* a,unsigned ptr){
 asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
              :"=r"(a[0]),"=r"(a[1]),"=r"(a[2]),"=r"(a[3]):"r"(ptr):"memory");
}
DEV void mma(float* c,unsigned* a,unsigned b0,unsigned b1){
 asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
              "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
              :"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
              :"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));
}

// 4-warp variant, 64 x 64 per warp
DEV void stage4(unsigned dst,const unsigned short* src,int n,int k){
  int t=threadIdx.x,r=t/4,j=t%4;
  #pragma unroll
  for(int i=0;i<128;i+=32){
    unsigned p=dst+(r+i)*64+(j^(r%4))*16;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(p),"l"(src+(r+i)*n+k+j*8):"memory");
  }
}

#define TC_ARGS const unsigned short* x,const unsigned short* w,float* y,int n
template<int Stages, bool Swizzle> DEV void tc(TC_ARGS){
 __shared__ __align__(16) unsigned char buf[16384*Stages];
 unsigned base=smem_addr(buf);
 int tid=threadIdx.x,l=tid%32,warp_id=tid/32;
 int r=blockIdx.y*128,c=blockIdx.x*128;
 if constexpr(Swizzle){
   r=((blockIdx.y/4)*4+blockIdx.x%4)*128;
   c=(blockIdx.x/4*4+blockIdx.y%4)*128;
 }
 int wr=warp_id/2*64,wc=warp_id%2*64;
 x+=r*n;w+=c*n;
 float z[4][4][8]={};
 stage4(base,x,n,0);stage4(base+8192,w,n,0);
 asm volatile("cp.async.commit_group;");
 if constexpr(Stages==3){
 stage4(base+16384,x,n,32);stage4(base+24576,w,n,32);
 asm volatile("cp.async.commit_group;");
 }
 for(int a=0;a<n;a+=32){
   unsigned dst=base+((a/32)%Stages)*16384;
   if constexpr(Stages==3)asm volatile("cp.async.wait_group 1;":::"memory");
   else asm volatile("cp.async.wait_group 0;":::"memory");
   __syncthreads();
   int future=a+32*(Stages-1);
   if(future<n){
     unsigned next=base+((a/32+Stages-1)%Stages)*16384;
     stage4(next,x,n,future);stage4(next+8192,w,n,future);
   }
   asm volatile("cp.async.commit_group;");
   #pragma unroll
   for(int k=0;k<2;k++){
     unsigned ptr=dst+(l%16)*64+((l/16+2*k)^(l%4))*16;
     unsigned A[4][4],B[4][4];
     #pragma unroll
     for(int i=0;i<4;i++)frag(A[i],ptr+(wr+i*16)*64);
     #pragma unroll
     for(int j=0;j<4;j++)frag(B[j],ptr+8192+(wc+j*16)*64);
     #pragma unroll
     for(int i=0;i<4;i++){
       #pragma unroll
       for(int j=0;j<4;j++){
         mma(z[i][j],A[i],B[j][0],B[j][2]);
         mma(z[i][j]+4,A[i],B[j][1],B[j][3]);
       }
     }
   }
 }
 #pragma unroll
 for(int i=0;i<4;i++){
   #pragma unroll
   for(int j=0;j<4;j++){
     #pragma unroll
     for(int k=0;k<4;k++){
       int pos=(r+wr+i*16+l/4+k%2*8)*n+c+wc+j*16+l%4*2+k/2*8;
       *(float2*)(y+pos)=make_float2(z[i][j][2*k],z[i][j][2*k+1]);
     }
   }
 }
}


ENTRY tc4(TC_ARGS){tc<2,false>(x,w,y,n);}
ENTRY tc4s(TC_ARGS){tc<2,true>(x,w,y,n);}
ENTRY tc4p(TC_ARGS){tc<3,true>(x,w,y,n);}
