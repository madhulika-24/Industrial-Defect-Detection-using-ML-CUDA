// Shared CPU/GPU maths, recovered from PCAP_Walkthrough.ipynb.
#pragma once
#include <math.h>
#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif
#define NF 6
#define TILE 16
static const float kWeights[4][25] = {
  {1/256.f,4/256.f,6/256.f,4/256.f,1/256.f, 4/256.f,16/256.f,24/256.f,16/256.f,4/256.f,
   6/256.f,24/256.f,36/256.f,24/256.f,6/256.f, 4/256.f,16/256.f,24/256.f,16/256.f,4/256.f,
   1/256.f,4/256.f,6/256.f,4/256.f,1/256.f},
  {-1,0,1,-2,0,2,-1,0,1},{-1,-2,-1,0,0,0,1,2,1},{0,1,0,1,-4,1,0,1,0}};
HD inline int clampi(int v,int lo,int hi){return v<lo?lo:(v>hi?hi:v);}
HD inline float convAt(const float* in,int w,int h,int x,int y,const float* k,int r){
  float s=0.f; int ks=2*r+1;
  for(int dy=-r;dy<=r;dy++) for(int dx=-r;dx<=r;dx++)
    s+=k[(dy+r)*ks+(dx+r)]*in[clampi(y+dy,0,h-1)*w+clampi(x+dx,0,w-1)];
  return s;
}
HD inline float localStdAt(const float* in,int w,int h,int x,int y,int r){
  float s=0.f;
  for(int dy=-r;dy<=r;dy++) for(int dx=-r;dx<=r;dx++) s+=in[clampi(y+dy,0,h-1)*w+clampi(x+dx,0,w-1)];
  float n=(float)((2*r+1)*(2*r+1)),m=s/n,s2=0.f;
  for(int dy=-r;dy<=r;dy++) for(int dx=-r;dx<=r;dx++){
    float d=in[clampi(y+dy,0,h-1)*w+clampi(x+dx,0,w-1)]-m; s2+=d*d;}
  return sqrtf(s2/n);
}
HD inline float anomalyAt(const float* f,const float* mean,const float* sd,int i,int n){
  float a=0.f;
  for(int k=0;k<NF;k++) a=fmaxf(a,fabsf((f[k]-mean[k*n+i])/sd[k*n+i]));
  return a;
}
