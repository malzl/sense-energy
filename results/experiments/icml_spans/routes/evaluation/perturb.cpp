// Two controlled changes to the within-day dependence of an ensemble.
// Each is a permutation of the ensemble members at each time point.
#include <algorithm>
#include <random>
#include <vector>
#include <utility>
using namespace std;
extern "C" int perturb(int n,int m,int t,int seed,const double *x,double *low,double *high) {
    mt19937 gen(seed);
    vector<pair<double,int>> cap(m);
    vector<double> a(m),b(m);
    for(int s=0;s<n;s++,x+=m*t,low+=m*t,high+=m*t){
        for(int i=0;i<m;i++)cap[i]={*max_element(x+i*t,x+(i+1)*t)-.20,i};
        sort(cap.begin(),cap.end());
        for(int j=0;j<t;j++){
            int u=0,v=0;
            for(auto [limit,i]:cap) {
                double y=x[i*t+j];
                if(y<=limit)a[u++]=y;else b[v++]=y;
            }
            sort(a.begin(),a.begin()+u);
            shuffle(b.begin(),b.begin()+v,gen);
            int k=0, eligible=0;
            for(auto [limit,i]:cap) {
                double y=x[i*t+j];
                if (y<=limit) {
                    // Ascending limits guarantee a valid matching. Eligible
                    // entries occupy [k,eligible); untested tail stays sorted.
                    while(eligible<u&&a[eligible]<=limit)eligible++;
                    if(eligible<=k)return 1;
                    swap(a[k],a[uniform_int_distribution<int>(k,eligible-1)(gen)]);
                    low[i*t+j]=a[k++]; high[i*t+j]=y;
                }else{low[i*t+j]=y;high[i*t+j]=b[--v];}
            }
        }
    }
    return 0;
}

// Matched sensitivity. Pair members disjointly in random order, then
// exchange the same number of eligible pairs on each side at each time.
extern "C" int matched(int n,int m,int t,int seed,const double *x,double *low,double *high) {
    mt19937 gen(seed);
    vector<double> cap(m);
    vector<int> idx(m);
    vector<pair<int,int>> below,near;
    for(int s=0;s<n;s++,x+=m*t,low+=m*t,high+=m*t){
        for(int i=0;i<m;i++){
            cap[i]=*max_element(x+i*t,x+(i+1)*t)-.20;
            idx[i]=i;
        }
        copy(x,x+m*t,low);copy(x,x+m*t,high);
        for(int j=0;j<t;j++){
            below.clear(); near.clear();
            shuffle(idx.begin(),idx.end(),gen);
            for(int w=0;w+1<m;w+=2) {
                int i=idx[w],k=idx[w+1],a=i*t+j,b=k*t+j;
                if(x[a]==x[b])continue;
                if(max(x[a],x[b])<=min(cap[i],cap[k]))below.emplace_back(a,b);
                if(x[a]>cap[i]&&x[b]>cap[k])near.emplace_back(a,b);
            }
            int u=min(near.size(),below.size());
            for(int w=0;w<u;w++){
                swap(low[below[w].first],low[below[w].second]);
                swap(high[near[w].first],high[near[w].second]);
            }
        }
    }
    return 0;
}
