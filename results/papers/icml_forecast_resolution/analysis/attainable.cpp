// a[m] = smallest feasible maximum change on m+1 disjoint paths.
// Only the order and absolute differences of adjacent marginal values are used.
#include <vector>
#include <cmath>
#include <algorithm>
extern "C" void compute(int b,int t,int m,const double* z,double* out) {
 for(int r=0;r<b;++r,z+=t*m,out+=m){
   std::vector<double> v;
   for(int j=1;j<t;++j) for(int i=0;i<m;++i) for(int k=0;k<m;++k)
     v.push_back(std::abs(z[m*j+i]-z[m*(j-1)+k]));
   std::sort(v.begin(),v.end());
   auto feasible=[&](double a,int count){
     std::vector<int> head(t,0);
     for(int k=0;k<count;++k){
       int j=0;
       while(j<t-1){
         double d=z[j*m+head[j]]-z[(j+1)*m+head[j+1]];
         if(d>a){if(++head[j+1]>=m)return false;}
         else if(d< -a){if(++head[j]>=m)return false;if(j>0)--j;}
         else ++j;
       }
       if(k<count-1) for(int& i:head) if(++i>=m)return false;
     }
     return true;
   };
   int first=0;
   for(int n=1;n<=m;++n){
     int l=first,h=v.size()-1;
     while(l<h){
       int j=(l+h)/2;
       if(feasible(v[j],n))h=j;
       else l=j+1;
     }
     out[n-1]=v[l]; first=l;
   }
 }
}
