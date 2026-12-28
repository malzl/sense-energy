// Exact minimisation within each chosen pair. Keep the original values on ties.
#include <algorithm>
#include <vector>
#include <cmath>

extern "C" void swap_pairs(int batches, int n, int h, double lambda, int sweeps,
                           const double *x, double *y) {
    std::vector<unsigned char> back(h*2);
    for (int k=0; k<batches; ++k) {
        for (int sweep=0; sweep<sweeps; ++sweep)
            for (int i=0; i<n; ++i) for (int j=i+1; j<n; ++j) {
                // In sum and difference coordinates only the difference can change.
                const int u=(k*n+i)*h, v=(k*n+j)*h;
                double last[2]={}, value[2]={}, original=0;
                for (int t=0; t<h; ++t) {
                    const double dx=x[u+t]-x[v+t], dy=y[u+t]-y[v+t];
                    const double e[2]={dy-dx,-dy-dx};
                    double next[2];
                    for (int b=0;b<2;++b) {
                        const double a=e[b]-last[0], c=e[b]-last[1];
                        const double v0=t ? value[0]+lambda*a*a : 0.;
                        const double v1=t ? value[1]+lambda*c*c : 0.;
                        back[t*2+b]=(v1<v0);
                        next[b]=e[b]*e[b]+std::min(v0,v1);
                    }
                    const double diff=e[0]-last[0];
                    original+=e[0]*e[0]+(t ? lambda*diff*diff : 0.);
                    for (int b=0;b<2;++b) {last[b]=e[b]; value[b]=next[b];}
                }
                int b=(value[1]<value[0]);
                if (value[b]<original*(1-1.e-12)) {
                    for (int t=h-1;t>=0;--t) {
                        if (b) std::swap(y[u+t],y[v+t]);
                        b=back[t*2+b];
                    }
                }
            }
    }
}
