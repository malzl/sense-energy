// A price per marginal atom relaxes the time-specific assignment constraints.
// Optimise one time vector exactly per update. Other times stay fixed.
#include <vector>
#include <algorithm>
#include <limits>
#include <cmath>

struct Assignment {
  int n;
  std::vector<double> u, v, slack, dual;
  std::vector<int> row, pred;
  std::vector<bool> used;
  Assignment(int m) : n(m), u(n+1), v(n+1), slack(n+1), dual(n+1),
     row(n+1), pred(n+1), used(n+1) {}

  // Shortest augmenting paths for square matrices with arbitrary real costs.
  void fit(const double* cost, bool transposed) {
    std::fill(row.begin(),row.end(),0);
    std::fill(u.begin(),u.end(),0.);
    std::fill(v.begin(),v.end(),0.);
    for(int r=1;r<=n;++r) {
      std::fill(slack.begin(),slack.end(),std::numeric_limits<double>::infinity());
      std::fill(used.begin(),used.end(),false);
      row[0]=r;
      int j=0;
      do {
        used[j]=true;
        int i=row[j], next=0;
        for(int s=1;s<=n;++s) if(!used[s]) {
          double val=cost[transposed ? (s-1)*n+i-1 : (i-1)*n+s-1]-u[i]-v[s];
          if (val<slack[s]) { pred[s]=j; slack[s]=val; }
          if (slack[s]<slack[next]) next=s;
        }
        const double step=slack[next];
        for(int s=0;s<=n;++s) {
          if (used[s]) { u[row[s]]+=step; v[s]-=step; }
          else slack[s]-=step;
        }
        j=next;
      } while(row[j]!=0);
      do {
        row[j]=row[pred[j]];
        j=pred[j];
      } while(j!=0);
    }
  }

  // Average two price vectors, each optimal for the current time.
  void centre(const double* a) {
    fit(a,false);
    dual=v;
    fit(a,true);
    for(int i=1;i<=n;++i)dual[i]=(dual[i]+u[i])*.5;
  }
};

extern "C" void pricebounds(int b,int n,int h,double lam,int sweeps,
    const double *x,const double *q,double *out) {
  std::vector<double> price(n*h), delta(n*n*h), left(n*n*h), right(n*n*h), local(n*n);
  Assignment ass(n);
  const int width=n*n;
  for (int k=0;k<b;++k) {
    std::fill(price.begin(),price.end(),0.);
    std::fill(left.begin(),left.end(),0.);
    std::fill(right.begin(),right.end(),0.);
    for(int t=0;t<h;++t)for(int i=0;i<n;++i)for(int j=0;j<n;++j)
      delta[t*width+i*n+j]=q[k*h*n+j*h+t]-x[k*h*n+i*h+t];
    // Messages exclude unary costs at the destination. At all times minimise
    // over the path of a single source, conditional only on its current atom.
    auto send=[&](int t,int next,std::vector<double>& msgs) {
      for(int i=0;i<n;++i) {
        const int base=width*t+n*i, dest=width*next+n*i;
        double* dst=&msgs[dest];
        std::fill(dst,dst+n,std::numeric_limits<double>::infinity());
        for(int j=0;j<n;++j) {
          double d=delta[base+j];
          double unary=d*d-price[n*t+j]+msgs[base+j];
          for(int l=0;l<n;++l) {
            double diff=d-delta[dest+l];
            dst[l]=std::min(dst[l],unary+lam*diff*diff);
          }
        }
      }
    };
    for(int t=h-1;t>0;--t)send(t,t-1,right);
    double best=0., pricesum=0.;
    for(int s=0;s<sweeps;++s) {
      int sign=s%2==0?1:-1;
      for(int a=0;a<h;++a) {
        int t=sign==1?a:h-1-a;
        for(int l=0;l<width;++l){
          int p=width*t+l;
          local[l]=left[p]+right[p]+delta[p]*delta[p];
        }
        ass.centre(local.data());
        for(int j=0;j<n;++j) {
          double& p=price[t*n+j];
          pricesum+=ass.dual[j+1]-p;
          p=ass.dual[j+1];
        }
        // This calculation remains a valid lower bound for arbitrary prices.
        double val=pricesum;
        for(int i=0;i<n;++i){
          double lo=std::numeric_limits<double>::infinity();
          for(int j=0;j<n;++j)lo=std::min(lo,local[i*n+j]-price[t*n+j]);
          val+=lo;
        }
        best=std::max(best,val);
        if (a+1<h) {
          if(sign==1) send(t,t+1,left);
          else send(t,t-1,right);
        }
      }
      out[k*sweeps+s]=best;
    }
  }
}
