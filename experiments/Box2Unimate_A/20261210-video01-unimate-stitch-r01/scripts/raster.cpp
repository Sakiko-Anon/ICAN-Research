#include <algorithm>
#include <cmath>
#include <vector>
extern "C" void raster(const float *v, const int *tri, const unsigned char *mat, int nt, unsigned char *im, int w, int h){
 std::vector<float> zbuf(w*h,-1e30f);
 for(int i=0;i<nt;++i){
  const float *a=v+3*tri[i*3],*b=v+3*tri[i*3+1],*c=v+3*tri[i*3+2];
  float ux=b[0]-a[0],uy=b[1]-a[1],uz=b[2]-a[2],vx=c[0]-a[0],vy=c[1]-a[1],vz=c[2]-a[2];
  float det=ux*vy-uy*vx;if(std::abs(det)<.01f)continue;
  int x0=std::max(0,(int)std::floor(std::min({a[0],b[0],c[0]}))),x1=std::min(w-1,(int)std::ceil(std::max({a[0],b[0],c[0]})));
  int y0=std::max(0,(int)std::floor(std::min({a[1],b[1],c[1]}))),y1=std::min(h-1,(int)std::ceil(std::max({a[1],b[1],c[1]})));
  float nx=uy*vz-uz*vy,ny=uz*vx-ux*vz,sz=std::sqrt(nx*nx+ny*ny+det*det);
  float lit=.48f+.52f*std::abs((-.22f*nx-.36f*ny+.91f*det)/sz);
  for(int y=y0;y<=y1;++y)for(int x=x0;x<=x1;++x){
   float px=x+.5f-a[0],py=y+.5f-a[1];
   float u=(px*vy-py*vx)/det,vv=(ux*py-uy*px)/det;
   if(u<0||vv<0||u+vv>1)continue;
   float z=a[2]+u*uz+vv*vz;int k=y*w+x;
   if(z<=zbuf[k])continue;zbuf[k]=z;
   for(int t=0;t<3;++t)im[3*k+t]=static_cast<unsigned char>(std::clamp(mat[3*i+t]*lit,0.f,255.f));
  }
 }
}

