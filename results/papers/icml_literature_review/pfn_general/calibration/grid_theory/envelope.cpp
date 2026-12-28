// Compute exact least possible maximum change of a correction for each row.
#include <algorithm>
#include <cmath>

extern "C" void envelopes(int rows, int n, double *lo, double *hi, double *slopes) {
  for(int row=0; row<rows; ++row, lo+=n, hi+=n) {
    double r=0;
    for(int t=1;t<n;++t) {
      for(int s=0;s<t;++s) {
        double d=std::max(lo[t]-hi[s],lo[s]-hi[t]);
        if (d>r*(t-s)) r=d/(t-s);
      }
    }
    for(int t=1;t<n;++t) {
      lo[t]=std::max(lo[t],lo[t-1]-r);
      hi[t]=std::min(hi[t],hi[t-1]+r);
    }
    for(int t=n-2;t>=0;--t) {
      lo[t]=std::max(lo[t],lo[t+1]-r);
      hi[t]=std::min(hi[t],hi[t+1]+r);
    }
    slopes[row]=r;
  }
}
