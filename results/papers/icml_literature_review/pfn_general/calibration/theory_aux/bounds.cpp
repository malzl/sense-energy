// Exact threshold bounds for maximum absolute increments with empirical margins.
// Layout is (case, time, member). Each margin and each reference is sorted.
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

namespace {
struct Instance {
    int t,n;
    const double* q;
    std::vector<int> head,match,seen;
    std::vector<double> candidates;
    Instance(int T,int N,const double* Q) : t(T),n(N),q(Q),head(T),match(T*N),seen(T*N) {}
    // Upper CDF bound. The monotone full-path match is attained by taking the
    // earliest feasible trajectory in sorted order, then repeating.
    int upper(double z) {
        if(z<0) return 0;
        std::fill(head.begin(),head.end(),0);
        int k=0;
        while(true){
            int i=0;
            while(i<t-1) {
                double d=q[i*n+head[i]]-q[(i+1)*n+head[i+1]];
                if (d>z) {
                    if(++head[i+1]==n) return k;
                } else if (d< -z) {
                    if(++head[i]==n) return k;
                    if(i>0) --i;
                } else ++i;
            }
            ++k;
            for(int &h:head) if(++h==n) return k;
        }
    }
    // A matched edge is a witness that a trajectory fails the bound.
    bool augment(int i,double z,int epoch) {
        int a=i/n;
        for(int b:{a-1,a+1}) {
            if(b<0||b>=t) continue;
            const double x=q[i];
            for(int j=b*n;j<(b+1)*n;++j) {
                if(seen[j]==epoch || std::abs(x-q[j])<=z) continue;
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
        std::fill(match.begin(),match.end(),-1);
        std::fill(seen.begin(),seen.end(),-1);
        int k=0;
        for(int a=0;a<t;a+=2) for(int i=a*n;i<(a+1)*n;++i)
            if(augment(i,z,i)&&++k>=n) return 0;
        return n-k;
    }
    // k from 1 through n. Locate the first achievable threshold for a CDF bound.
    double invert(int k,bool high) {
        if(candidates.empty()) {
            candidates.reserve((t-1)*n*n);
            for(int a=0;a<t-1;++a)for(int i=0;i<n;++i)for(int j=0;j<n;++j)
                candidates.push_back(std::abs(q[a*n+i]-q[(a+1)*n+j]));
            std::sort(candidates.begin(),candidates.end());
        }
        int lo=0,hi=int(candidates.size())-1;
        while(lo<hi) {
            int m=(lo+hi)/2;
            if((high?upper(candidates[m]):lower(candidates[m]))>=k) hi=m;
            else lo=m+1;
        }
        return candidates[lo];
    }
    void clip(const double *x,double *y) {
        for(int k=1;k<=n;k++){
            const double r=x[k-1];
            if(upper(r)<k) y[k-1]=invert(k,true);
            else if(lower(std::nextafter(r,-INFINITY))>=k) y[k-1]=invert(k,false);
            else y[k-1]=r;
        }
    }
};
}
extern "C" void project(int b,int t,int n,const double *q,const double *x,double *y) {
    for(int i=0;i<b;++i) Instance(t,n,q+i*t*n).clip(x+i*n,y+i*n);
}
extern "C" void bounds(int t,int n,const double *q,int m,const double *r,int *l,int *u) {
    Instance instance(t,n,q);
    for(int i=0;i<m;i++) {l[i]=instance.lower(r[i]);u[i]=instance.upper(r[i]);}
}
