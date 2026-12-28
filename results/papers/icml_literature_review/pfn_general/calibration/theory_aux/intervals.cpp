// Threshold bounds with quantile constraints. All cells have equal probability.
// Bounds in each time column are nondecreasing. Cells may repeat or overlap.
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>
namespace {
struct Instance {
    int t,n;
    const double *lo,*hi;
    std::vector<int> head,match,seen;
    std::vector<double> y;
    double span;
    Instance(int T,int N,const double* L,const double* H): t(T),n(N),lo(L),hi(H),
                head(T),match(T*N),seen(T*N),y(T),span(0) {
        double a=INFINITY,b=-INFINITY;
        for(int i=0;i<t*n;i++) for(double s:{lo[i],hi[i]}) if(std::isfinite(s)) {
            a=std::min(a,s);
            b=std::max(b,s);
        }
        if(a<=b) span=std::nextafter(b-a,INFINITY);
    }
    int upper(double z) {
        if(z<0) return 0;
        std::fill(head.begin(),head.end(),0);
        int k=0;
        while(true){
            bool changed=false;
            // Smallest z-Lipschitz majorant of the active lower endpoints.
            y[0]=lo[head[0]];
            for(int i=1;i<t;++i)y[i]=std::max(lo[i*n+head[i]],y[i-1]-z);
            for(int i=t-2;i>=0;--i)y[i]=std::max(y[i],y[i+1]-z);
            for(int i=0;i<t;++i)while(y[i]>hi[i*n+head[i]]){
                changed=true;
                if(++head[i]==n)return k;
            }
            if(changed)continue;
            ++k;
            for(int &h:head) if(++h==n)return k;
        }
    }
    bool augment(int i,double z,int epoch) {
        int a=i/n;
        for(int b:{a-1,a+1}) {
            if(b<0||b>=t)continue;
            for(int j=b*n;j<(b+1)*n;++j) {
                if(seen[j]==epoch || (hi[i]-lo[j]<=z&&hi[j]-lo[i]<=z)) continue;
                seen[j]=epoch;
                if(match[j]==-1 || augment(match[j],z,epoch)) {
                    match[j]=i;
                    return true;
                }
            }
        }
        return false;
    }
    int lower(double z) {
        if(z<0)return 0;
        std::fill(match.begin(),match.end(),-1);
        std::fill(seen.begin(),seen.end(),-1);
        int k=0;
        for(int a=0;a<t;a+=2)for(int i=a*n;i<(a+1)*n;++i)
            if(augment(i,z,i)&&++k>=n) return 0;
        return n-k;
    }
    double inverse(int j,bool high,double z){
        double a=0,b=std::max(z,span);
        if((high?upper(0.):lower(0.))>=j)return 0;
        for(int i=0;i<60;i++){
            double mid=(a+b)*.5;
            if(mid==a||mid==b)break;
            if((high?upper(mid):lower(mid))>=j)b=mid;else a=mid;
        }
        return b;
    }
    void clip(int m,const double *x,const int *j,double *z) {
        double last=-INFINITY;
        int l=0,u=0;
        for(int i=0;i<m;++i){
            if(x[i]!=last){
                u=upper(x[i]); l=lower(std::nextafter(x[i],-INFINITY)); last=x[i];
            }
            if(u<j[i]) z[i]=inverse(j[i],true,x[i]);
            else if(l>=j[i]) z[i]=inverse(j[i],false,x[i]);
            else z[i]=x[i];
        }
    }
};
}
extern "C" void project(int b,int t,int n,int m,const double *lo,const double *hi,const double *x,const int *j,double *y) {
    for(int i=0;i<b;++i) Instance(t,n,lo+i*t*n,hi+i*t*n).clip(m,x+i*m,j,y+i*m);
}
extern "C" void bounds(int t,int n,const double *lo,const double *hi,int m,const double *r,int *l,int *u) {
    Instance instance(t,n,lo,hi);
    for(int i=0;i<m;i++) {l[i]=instance.lower(r[i]);u[i]=instance.upper(r[i]);}
}
