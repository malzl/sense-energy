// CPU reproduction of the daily 64-path objective in tomo_variants.py.
// Each worker optimises one case. Arrays are time-major so the 64 members
// of one forecast are contiguous. No intermediate paths are written to disk.
#include <cmath>
#include <algorithm>
#include <numeric>
#include <array>
#include <vector>
#include <cassert>
#ifdef __AVX512F__
#include <immintrin.h>
#endif
namespace {
constexpr int T=48,N=64,L=T*N;
using Row=std::array<float,N>;
using Mat=std::array<float,L>;
#ifdef __AVX512F__
// A sorting network carries the original indices along with the values.
// Deterministic exchanges at ties preserve both values.
template<int K,int J,int B>
inline void lane(__m512 *v,__m512i *id) {
    if constexpr(J>=16) {
        if constexpr((B*16 & J)==0) {
            constexpr int C=B+J/16;
            auto take=_mm512_cmp_ps_mask(v[B],v[C],(B*16 & K)?_CMP_LT_OQ:_CMP_GT_OQ);
            auto t=_mm512_mask_blend_ps(take,v[B],v[C]);
            v[C]=_mm512_mask_blend_ps(take,v[C],v[B]); v[B]=t;
            auto u=_mm512_mask_blend_epi32(take,id[B],id[C]);
            id[C]=_mm512_mask_blend_epi32(take,id[C],id[B]); id[B]=u;
        }
    } else {
        const auto ix=_mm512_setr_epi32(0^J,1^J,2^J,3^J,4^J,5^J,6^J,7^J,
                                        8^J,9^J,10^J,11^J,12^J,13^J,14^J,15^J);
        auto other=_mm512_permutexvar_ps(ix,v[B]);
        auto peer=_mm512_permutexvar_epi32(ix,id[B]);
        constexpr unsigned up=[](){unsigned a=0;
            for(int i=0;i<16;++i)if( bool((16*B+i)&K)==bool(i&J) )a|=(1u<<i);
            return a;}();
        __mmask16 take=(up&_mm512_cmp_ps_mask(v[B],other,_CMP_GT_OQ)) |
                         (~up&_mm512_cmp_ps_mask(v[B],other,_CMP_LT_OQ));
        v[B]=_mm512_mask_blend_ps(take,v[B],other);
        id[B]=_mm512_mask_blend_epi32(take,id[B],peer);
    }
}
template<int K,int J>
__attribute__((always_inline)) inline void sortstage(__m512 *v,__m512i *id) {
    lane<K,J,0>(v,id);lane<K,J,1>(v,id);lane<K,J,2>(v,id);lane<K,J,3>(v,id);
    if constexpr(J>1) sortstage<K,J/2>(v,id);
    else if constexpr(K<N) sortstage<K*2,K>(v,id);
}
#endif
// Return SSE and the residuals in original member order.
__attribute__((noinline)) float resid(const float *x,const float *q,float *d){
#ifdef __AVX512F__
    __m512 v[4]; __m512i id[4]; auto e=_mm512_setzero_ps();
    auto ix=_mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
    for(int k=0;k<4;k++){v[k]=_mm512_loadu_ps(x+k*16);id[k]=_mm512_add_epi32(ix,_mm512_set1_epi32(16*k));}
    sortstage<2,1>(v,id);
    for(int k=0;k<4;k++){
        auto r=_mm512_sub_ps(v[k],_mm512_loadu_ps(q+k*16));
        _mm512_i32scatter_ps(d,id[k],r,4);e=_mm512_fmadd_ps(r,r,e);
    }
    return _mm512_reduce_add_ps(e);
#else
    std::array<int,N> idx;std::iota(idx.begin(),idx.end(),0);
    std::sort(idx.begin(),idx.end(),[&](int a,int b){return x[a]<x[b];});
    float e=0;for(int n=0;n<N;n++){float r=x[idx[n]]-q[n]; d[idx[n]]=r;e+=r*r;}
    return e;
#endif
}
struct Mask{int n=0,t[T];};
float eval(const float *x,const float *marg,const float *q,const Mask *m,int K,float *grad,float step_weight){
    float loss=0; Row du,dh,dl,sum,hi,lo;
    if(grad)std::fill(grad,grad+L,0);
    for(int k=0;k<K;k++){
        auto& a=m[k];float w=1.0f/(a.n*a.n);
        const float *f=x+a.t[0];
        for(int i=0;i<N;i++)sum[i]=hi[i]=lo[i]=f[i];
        for(int j=1;j<a.n;j++){
            const float *b=x+a.t[j];
            for(int i=0;i<N;i++){sum[i]+=b[i];hi[i]=std::max(hi[i],b[i]);lo[i]=std::min(lo[i],b[i]);}
        }
        loss+=w*resid(sum.data(),q+3*k*N,du.data());
        loss+=resid(hi.data(),q+(3*k+1)*N,dh.data());
        loss+=resid(lo.data(),q+(3*k+2)*N,dl.data());
        if(!grad)continue;
        Row nh={},nl={};
        for(int j=0;j<a.n;j++){
            const float *b=x+a.t[j];
            for(int i=0;i<N;i++){nh[i]+=b[i]==hi[i];nl[i]+=b[i]==lo[i];}
        }
        for(int i=0;i<N;i++){du[i]*=w;dh[i]/=nh[i];dl[i]/=nl[i];}
        for(int j=0;j<a.n;j++){
            const float *b=x+a.t[j];float *g=grad+a.t[j];
            for(int i=0;i<N;i++)g[i]+=du[i]+(b[i]==hi[i]?dh[i]:0.f)+(b[i]==lo[i]?dl[i]:0.f);
        }
    }
    for(int t=0;t<T;t++){
        loss+=step_weight*resid(x+t*N,marg+t*N,du.data());
        if(grad)for(int i=0;i<N;i++)grad[t*N+i]+=step_weight*du[i];
    }
    return loss;
}
}
extern "C" float verify(const float*x,const float*q,float*d){return resid(x,q,d);}
extern "C" void solve(int count,int K,const int*mask,const float*marg,const float*target,
                       const float*eps,float*out,float*diagnostic,int steps,int threads,float step_weight) {
    std::vector<Mask> sets(K);
    for(int k=0;k<K;k++){
        auto &a=sets[k];
        for(int t=0;t<T;t++)if(mask[k*T+t])a.t[a.n++]=t*N;
        assert(a.n>0);
    }
#pragma omp parallel for schedule(dynamic,2) num_threads(threads)
    for(int r=0;r<count;r++){
        const float *z=marg+r*L,*q=target+r*K*N*3,*e=eps+r*L;
        float *x=out+r*L;
        Mat tmp,grad,v={},u={};
        float best=1.e30f;
        for(float rho:{0.f,.5f,.75f,.88f,.92f,.95f,.97f,.985f,.995f}){
            Row h={};float sd=std::sqrt(1-rho*rho);
            for(int t=0;t<T;t++){
                for(int i=0;i<N;i++)h[i]=t?rho*h[i]+sd*e[t*N+i]:e[i];
                std::array<int,N> idx;std::iota(idx.begin(),idx.end(),0);
                std::sort(idx.begin(),idx.end(),[&](int a,int b){return h[a]<h[b];});
                for(int i=0;i<N;i++)tmp[t*N+idx[i]]=z[t*N+i];
            }
            float err=eval(tmp.data(),z,q,sets.data(),K,nullptr,step_weight);
            if(err<best){best=err;std::copy(tmp.begin(),tmp.end(),x);}
        }
        diagnostic[r*2]=best;
        float scale=2.f/(K*3*N);
        for(int s=1;s<=steps;s++){
            eval(x,z,q,sets.data(),K,grad.data(),step_weight);
            float a=.03/(1-std::pow(.9,s)),b=1/std::sqrt(1-std::pow(.999,s));
            for(int i=0;i<L;i++){
                float g=grad[i]*scale;
                u[i]=.9f*u[i]+.1f*g;v[i]=.999f*v[i]+.001f*g*g;
                x[i]-=a*u[i]/(b*std::sqrt(v[i])+1.e-8f);
            }
        }
        for(int i=0;i<L;i++)x[i]=std::max(0.f,x[i]);
        diagnostic[r*2+1]=eval(x,z,q,sets.data(),K,nullptr,step_weight);
    }
}
