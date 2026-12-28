// CPU only. Prefix/suffix and span methods get identical, already scaled doubles.
// No input or per-case output is stored outside this process.
#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstring>

using namespace std;
using Clock = chrono::steady_clock;
constexpr int N=28;
constexpr double D=.20;
template<int T>
struct Extrema {
    struct Path { double pre[T+1], post[T+1], peak; int first,last; } a[N];
    void build(const double* y){
        for (auto &p:a){
#ifdef TWO_PASS
            p.pre[0]=p.post[T]=0;
            for(int i=0;i<T;i++){
                p.pre[i+1]=max(p.pre[i],y[i]);
                p.post[T-1-i]=max(p.post[T-i],y[T-1-i]);
            }
            p.peak=p.pre[T];
            p.first=0; p.last=T-1;
            while(y[p.first]!=p.peak) ++p.first;
            while(y[p.last]!=p.peak) --p.last;
#else
            // Fused forward/backward pass, keeping running extrema in
            // registers. A strict update preserves the outermost ties.
            double f=0,g=0;
            int l=0,r=T-1;
            p.pre[0]=p.post[T]=0;
            for(int i=0;i<T;i++){
                double front=y[i],back=y[T-1-i];
                if(front>f) l=i;
                if(back>g) r=T-1-i;
                f=max(front,f);g=max(back,g);
                p.pre[i+1]=f;
                p.post[T-1-i]=g;
            }
            p.first=l;p.last=r;p.peak=f;
#endif
            y+=T;
        }
    }
    template<int C>
    void score(int k,const double* d,double (&out)[C][T+1]) const{
        for(auto &p:a){
            // Only windows containing the first AND last maximum can help.
            int L=max(0,p.last-k+1), R=min(p.first,T-k);
            for (int i=L;i<=R;i++){
                double gap=p.peak-max(p.pre[i],p.post[i+k]);
                for(int c=0;c<C;c++) out[c][i]+=min(d[c],gap);
            }
        }
    }
};

template<int T>
struct Spans {
    // Preallocated workspace. Each triple stores inclusive 0-based endpoints
    // and its upper level. Marker for the first span replaces per-path counts.
    struct Atom { double upper; uint16_t l,r; bool first; };
    Atom a[N*(T/4)];
    int count;
    void build(const double *y){
        count=0;
        for(int p=0;p<N;p++,y+=T){
            int left[T],right[T],u=0,v=0;
            double f=-1,g=-1;
            for(int i=0;i<T;i++){
                if(y[i]>f){left[u++]=i; f=y[i];}
                if(y[T-1-i]>g){right[v++]=T-1-i; g=y[T-1-i];}
            }
            bool first=true;
            --u;--v;
            while(right[v]-left[u]+1<=T/4){
                double l=u>0?f-y[left[u-1]]:D;
                double r=v>0?f-y[right[v-1]]:D;
                double upper=min(D,min(l,r));
                a[count++]={upper,uint16_t(left[u]),uint16_t(right[v]),first};
                if(upper==D)break;
                if(l==upper)--u;
                if(r==upper)--v;
                first=false;
            }
        }
    }
    template<int C>
    void score(int k,const double* d,double (&out)[C][T+1]) const{
        double lo=0;
        for(int m=0;m<count;m++){
            auto &s=a[m];
            double base=s.first?0:lo;
            lo=s.upper;
            int L=max(0,int(s.r)-k+1), R=min(int(s.l),T-k);
            if(L>R) continue;
            // Each span affects an interval of possible starts.
            for(int c=0;c<C;c++){
                double increment=max(0.,min(d[c],lo)-base);
                out[c][L]+=increment;
                out[c][R+1]-=increment;
            }
        }
        for(int c=0;c<C;c++)
            for(int i=1;i<=T-k;i++) out[c][i]+=out[c][i-1];
    }
};

template<int T,int C,typename Rep>
__attribute__((noinline))
double decisions(const Rep &a,double* scores=nullptr,uint8_t* choices=nullptr){
    double d[C];
    if constexpr(C==3) {d[0]=.05;d[1]=.10;d[2]=.20;}
    else for(int i=0;i<C;i++)d[i]=(i+1)/100.;
    double checksum=0;
    for(int k=(C==3?T/12:1);k<=T/4;k+=(C==3?T/12:1)){
        double out[C][T+1]={};
        a.template score<C>(k,d,out);
        for(int c=0;c<C;c++){
            double best=0;
            for(int i=0;i<=T-k;i++) best=max(best,out[c][i]);
            int selected=0;
            // Uniform ties per setting. Sum tied indices as an observable
            // checksum. During verification compare each tied start itself.
            for(int i=0;i<=T-k;i++){
                bool choose=(best-out[c][i])<=N*d[c]*1e-12;
                if(choose) selected+=i+1;
                if(scores){*scores++=out[c][i]/N; *choices++=uint8_t(choose);}
            }
            checksum+=selected+best;
        }
    }
    return checksum;
}

template<int T,int C>
void verify(const double* raw,int n,double* result){
    constexpr int size=C==3 ? 9*(T+1)-3*T/2 : 20*((T+1)*T/4-(T/4)*(T/4+1)/2);
    // For C=3: k = T/12, T/6, T/4 so sum of k = T/2.
    double err=0;
    long long triples=0, mismatch=0;
    auto s=new double[size], t=new double[size];
    auto p=new uint8_t[size], q=new uint8_t[size];
    for(int i=0;i<n;i++,raw+=N*T){
        Extrema<T> direct;
        Spans<T> packed;
        direct.build(raw);packed.build(raw);
        triples+=packed.count;
        decisions<T,C>(direct,s,p);
        decisions<T,C>(packed,t,q);
        for(int j=0;j<size;j++){
            err=max(err,abs(s[j]-t[j]));
            mismatch+=p[j]!=q[j];
        }
    }
    delete[] s;delete[] t;delete[] p;delete[] q;
    result[0]=triples;result[1]=err;result[2]=mismatch;result[3]=size;
}

template<int T,int C,typename Rep>
void run(const double *raw,int n,double* result){
    double build=0,checksum=0;
    Rep rep;
    auto start=Clock::now();
    for(int i=0;i<n;i++,raw+=N*T){
        auto t=Clock::now();
        rep.build(raw);
        asm volatile("" : : "r"(&rep) : "memory");
        auto q=Clock::now();
        checksum+=decisions<T,C>(rep);
        build+=chrono::duration<double,micro>(q-t).count();
    }
    auto end=Clock::now();
    double total=chrono::duration<double,micro>(end-start).count();
    result[0]=build/n;result[1]=(total-build)/n;result[2]=total/n;
    result[3]=checksum;
}

template<int T,int C>
void invoke(int method,const double* x,int n,double* out){
    if(method==0)verify<T,C>(x,n,out);
    if(method==1)run<T,C,Extrema<T>>(x,n,out);
    if(method==2)run<T,C,Spans<T>>(x,n,out);
}

extern "C" void bench(int t,int c,int method,const double *x,int n,double* result){
    if(t==48 && c==3) invoke<48,3>(method,x,n,result);
    if(t==48 && c==20) invoke<48,20>(method,x,n,result);
    if(t==288 && c==3) invoke<288,3>(method,x,n,result);
    if(t==288 && c==20) invoke<288,20>(method,x,n,result);
}
