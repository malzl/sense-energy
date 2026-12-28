// Independent minimum distortion for each original path on a fixed grid.
// Inputs have dimensions cases, times, members.
#include <algorithm>
#include <cmath>
#include <vector>
extern "C" void distortion(int b,int t,int m,const double* x,const double* q,double* out){
 for(int s=0;s<b;++s,x+=t*m,q+=t*m,out+=m){
   std::vector<double> a(m), z(m);
   for(int i=0;i<m;++i){
     std::fill(a.begin(),a.end(),0.);
     for(int j=1;j<t;++j){
       auto u=q+m*(j-1);
       double dx=x[j*m+i]-x[(j-1)*m+i];
       std::fill(z.begin(),z.end(),INFINITY);
       for(int k=0;k<m;++k){
          double last=u[k]+dx;
          for(int l=0;l<m;++l)
             z[l]=std::min(z[l],std::max(a[k],std::abs(u[l+m]-last)));
       }
       a.swap(z);
     }
     out[i]=*std::min_element(a.begin(),a.end());
   }
 }
}

// All minimum distortions conditional on the assigned rank at just one time.
extern "C" void conditional(int b,int t,int m,const double* x,const double* q,double* out){
 for(int s=0;s<b;++s,x+=t*m,q+=t*m,out+=t*m*m){
   std::vector<double> a(m), z(m);
   for(int step: {1,-1}) for(int i=0;i<m;++i){
     std::fill(a.begin(),a.end(),0.);
     for(int j=step==1?1:t-2;j>=0 && j<t;j+=step){
       double dx=x[j*m+i]-x[(j-step)*m+i];
       std::fill(z.begin(),z.end(),INFINITY);
       for(int k=0;k<m;++k){
          double last=q[(j-step)*m+k]+dx;
          for(int l=0;l<m;++l)
             z[l]=std::min(z[l],std::max(a[k],std::abs(q[j*m+l]-last)));
       }
       auto p=out+(j*m+i)*m;
       for(int k=0;k<m;++k) p[k]=std::max(p[k],z[k]);
       a.swap(z);
     }
   }
 }
}
