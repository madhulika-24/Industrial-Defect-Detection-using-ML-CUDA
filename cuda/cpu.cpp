// Sequential CPU reference (one core). planes = gray,rg,yb; model = 6 planes.
#include <vector>
#include <chrono>
#include "filters.hpp"
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
static void conv(const float* in,float* out,int w,int h,int k){
  for(int y=0;y<h;y++) for(int x=0;x<w;x++) out[y*w+x]=convAt(in,w,h,x,y,kWeights[k],k==0?2:1);
}
API int cpu_run(const float* planes,const float* mean,const float* sd,int w,int h,float* out,float* ms){
  auto t0=std::chrono::steady_clock::now(); int n=w*h;
  std::vector<float> b(n),gx(n),gy(n),lap(n),mg(n),ls(n),c1(n),c2(n),raw(n);
  conv(planes,b.data(),w,h,0); conv(b.data(),gx.data(),w,h,1); conv(b.data(),gy.data(),w,h,2);
  conv(b.data(),lap.data(),w,h,3); conv(planes+n,c1.data(),w,h,0); conv(planes+2*n,c2.data(),w,h,0);
  for(int i=0;i<n;i++) mg[i]=sqrtf(gx[i]*gx[i]+gy[i]*gy[i]);
  for(int y=0;y<h;y++) for(int x=0;x<w;x++) ls[y*w+x]=localStdAt(b.data(),w,h,x,y,2);
  for(int i=0;i<n;i++){float f[NF]={b[i],mg[i],fabsf(lap[i]),ls[i],c1[i],c2[i]}; raw[i]=anomalyAt(f,mean,sd,i,n);}
  conv(raw.data(),out,w,h,0);
  *ms=std::chrono::duration<float,std::milli>(std::chrono::steady_clock::now()-t0).count();
  return 0;
}
