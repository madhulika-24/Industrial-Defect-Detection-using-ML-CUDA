// CUDA pipeline, reconstructed from the notebook excerpts. Returns 0 on success.
#include <cuda_runtime.h>
#include "filters.hpp"
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
__constant__ float cKern[4][25];
template<int R> __global__ void convTiled(const float* in,float* out,int w,int h,int kid){
  constexpr int S=TILE+2*R; __shared__ float tile[S][S];
  int bx=blockIdx.x*TILE,by=blockIdx.y*TILE;
  for(int i=threadIdx.y*TILE+threadIdx.x;i<S*S;i+=TILE*TILE){
    int ty=i/S,tx=i%S; tile[ty][tx]=in[clampi(by+ty-R,0,h-1)*w+clampi(bx+tx-R,0,w-1)];}
  __syncthreads();
  int x=bx+threadIdx.x,y=by+threadIdx.y; if(x>=w||y>=h) return;
  float s=0.f;
  for(int dy=-R;dy<=R;dy++) for(int dx=-R;dx<=R;dx++)
    s+=cKern[kid][(dy+R)*(2*R+1)+(dx+R)]*tile[threadIdx.y+R+dy][threadIdx.x+R+dx];
  out[y*w+x]=s;
}
__global__ void magK(const float* gx,const float* gy,float* m,int n){
  int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) m[i]=sqrtf(gx[i]*gx[i]+gy[i]*gy[i]);}
__global__ void stdK(const float* in,float* out,int w,int h){
  int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
  if(x<w&&y<h) out[y*w+x]=localStdAt(in,w,h,x,y,2);}
__global__ void scoreK(const float* b,const float* mg,const float* l,const float* s,const float* c1,const float* c2,
                       const float* mean,const float* sd,float* raw,int n){
  int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return;
  float f[NF]={b[i],mg[i],fabsf(l[i]),s[i],c1[i],c2[i]}; raw[i]=anomalyAt(f,mean,sd,i,n);}
#define CHK(c) do{ if((c)!=cudaSuccess){ rc=1; goto done; } }while(0)
API int gpu_run(const float* planes,const float* mean,const float* sd,int w,int h,float* out,float* ms){
  int n=w*h,rc=0; size_t B=(size_t)n*sizeof(float);
  float *p=0,*model=0,*buf=0; cudaEvent_t a=0,z=0;
  dim3 blk(TILE,TILE),grd((w+TILE-1)/TILE,(h+TILE-1)/TILE); int g1=(n+255)/256;
  CHK(cudaMalloc(&p,3*B)); CHK(cudaMalloc(&model,2*NF*B)); CHK(cudaMalloc(&buf,10*B));
  CHK(cudaMemcpyToSymbol(cKern,kWeights,sizeof(kWeights)));
  CHK(cudaMemcpy(p,planes,3*B,cudaMemcpyHostToDevice));
  CHK(cudaMemcpy(model,mean,NF*B,cudaMemcpyHostToDevice));
  CHK(cudaMemcpy(model+NF*n,sd,NF*B,cudaMemcpyHostToDevice));
  CHK(cudaEventCreate(&a)); CHK(cudaEventCreate(&z));
  {
    float *b=buf,*gx=b+n,*gy=gx+n,*lap=gy+n,*mg=lap+n,*ls=mg+n,*c1=ls+n,*c2=c1+n,*raw=c2+n,*sc=raw+n;
    CHK(cudaEventRecord(a));
    convTiled<2><<<grd,blk>>>(p,b,w,h,0);
    convTiled<1><<<grd,blk>>>(b,gx,w,h,1);
    convTiled<1><<<grd,blk>>>(b,gy,w,h,2);
    convTiled<1><<<grd,blk>>>(b,lap,w,h,3);
    convTiled<2><<<grd,blk>>>(p+n,c1,w,h,0);
    convTiled<2><<<grd,blk>>>(p+2*n,c2,w,h,0);
    magK<<<g1,256>>>(gx,gy,mg,n);
    stdK<<<grd,blk>>>(b,ls,w,h);
    scoreK<<<g1,256>>>(b,mg,lap,ls,c1,c2,model,model+NF*n,raw,n);
    convTiled<2><<<grd,blk>>>(raw,sc,w,h,0);
    CHK(cudaGetLastError()); CHK(cudaEventRecord(z)); CHK(cudaEventSynchronize(z));
    CHK(cudaEventElapsedTime(ms,a,z));
    CHK(cudaMemcpy(out,sc,B,cudaMemcpyDeviceToHost));
  }
done:
  cudaFree(p); cudaFree(model); cudaFree(buf);
  if(a) cudaEventDestroy(a); if(z) cudaEventDestroy(z);
  return rc;
}
