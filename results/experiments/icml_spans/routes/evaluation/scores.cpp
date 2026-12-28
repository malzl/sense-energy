// Scores for the discrete distribution supplied by an ensemble. No iid assumption.
#include <algorithm>
#include <cmath>
#include <vector>
#include <utility>
using namespace std;
namespace {
constexpr int B=4;
constexpr double delta=.05;
inline double unit(double x){return min(1.,max(0.,x));}
struct Profile {
    vector<double> left,right;
    double peak;
    void load(const double *v, int t){
        left.resize(t+1); right.resize(t+1);
        left[0]=right[t]=0.;
        for(int i=0;i<t;i++) left[i+1]=max(v[i],left[i]);
        for(int i=t-1;i>=0;i--) right[i]=max(v[i],right[i+1]);
        peak=left[t];
    }
    double gap(int i,int k) const {return peak-max(left[i],right[i+k]);}
};
// Endpoints change only at the observed distances below the peak.
void span(const double *v,int t,int h,double peak,double wt,vector<double>& p){
    vector<pair<double,int>> z;
    for(int i=0;i<t;i++) if(peak-v[i]<B*delta) z.emplace_back(peak-v[i],i);
    sort(z.begin(),z.end());
    int l=t,r=-1;
    const int states=h*t+1;
    for(int j=0;j<(int)z.size();j++){
        l=min(l,z[j].second); r=max(r,z[j].second);
        const bool over=r-l>=h;
        const int u=over?states-1:(r-l)*t+l;
        const double a=z[j].first/delta;
        const double b=over||j+1==(int)z.size()?B:z[j+1].first/delta;
        if(b>a) for(int f=0; f<B;f++)
           p[f*states+u]+=wt*max(0.,min(b,f+1.)-max(a,(double)f));
        if(over) break;
    }
}
}
extern "C" int score(int n,int m,int t,const double *x,const double *y,double *out) {
    if(t%12||t<12||m<1) return 1;
    int h=t/4, states=h*t+1, num=t*h-h*(h-1)/2;
    vector<Profile> path(m+1);
    vector<double> P(B*states),Y(B*states), roots(t*t),wm(t*t);
    double denom=0;
    for(int j=0;j<t;j++) for(int k=j+1;k<t;k++){wm[j*t+k]=1./(k-j); denom+=wm[j*t+k];}
    for(int row=0;row<n;row++,x+=t*m,y+=t,out+=13){
        fill(P.begin(),P.end(),0.);fill(Y.begin(),Y.end(),0.);
        fill(roots.begin(),roots.end(),0.);
        double energy=0,vs=0;
        for(int a=0;a<=m;a++){
            const double *v=a<m?x+a*t:y;
            path[a].load(v,t);
            span(v,t,h,path[a].peak,a<m?1./m:1.,a<m?P:Y);
            if(a==m) break;
            for(int j=0;j<t;j++)
              for(int k=j+1;k<t;k++) roots[j*t+k]+=sqrt(abs(v[j]-v[k]));
            for(int b=0;b<=a;b++){
                const double *w=b==a?y:x+t*b;
                double d=0;
                for(int j=0;j<t;j++) d+=(v[j]-w[j])*(v[j]-w[j]);
                energy+=sqrt(d/t)*(b==a?1./m:-1./m/m);
            }
        }
        for(int j=0;j<t;j++) for(int k=j+1;k<t;k++){
            double e=roots[j*t+k]/m-sqrt(abs(y[j]-y[k]));
            vs+=wm[j*t+k]*e*e;
        }
        double brier=0,zero=0,log1=0,log01=0,log5=0,uncovered=0,tmass=0,pmass=0;
        for(int i=0;i<B*states;i++){
            double p=P[i],r=Y[i];
            brier+=p*p-2*p*r;
            tmass+=r; pmass+=p;
            if(r>0){
                log1-=r*log(.99*p+.01/(num+1));
                log01-=r*log(.999*p+.001/(num+1));
                log5-=r*log(.95*p+.05/(num+1));
                if(p==0){zero=1; uncovered+=r;}
            }
        }
        if(abs(tmass-B)>1e-8||abs(pmass-B)>1e-8)return 2;
        double crps=0,gap4=0,sq=0,use=0,jv=-1,jr=0;
        int ties=0;
        for(int k=1;k<=h;k++){
            double top[B]={-1,-1,-1,-1},real[B]={};
            int nbest[B]={};
            for(int i=0;i<=t-k;i++){
                double S[B]={},obs=path[m].gap(i,k)/delta;
                for(int a=0;a<m;a++){
                    double g=path[a].gap(i,k)/delta;
                    for(int f=0;f<B;f++) S[f]+=unit(g-f);
                }
                double v=0;
                for(int f=0;f<B;f++){
                    double p=S[f]/m, r=unit(obs-f), bs=p*p-2*p*r+r;
                    crps+=bs;
                    if(k==t/6)gap4+=bs;
                    v+=p;
                    double val=v/(f+1),reward=unit(obs/(f+1));
                    sq+=(val-reward)*(val-reward);
                    if(k==t/12||k==t/6||k==h){
                        if(val>top[f]+1e-12){top[f]=val;real[f]=reward;nbest[f]=1;}
                        else if(abs(val-top[f])<=1e-12){real[f]+=reward;nbest[f]++;}
                        if((k==t/12&&f==3)||(k==t/6&&f==1)){
                            double u=5*v, got=5*(f+1)*reward;
                            if(u>jv+1e-10){jv=u;jr=got;ties=1;}
                            else if(abs(u-jv)<=1e-10){jr+=got;ties++;}
                        }
                    }
                }
            }
            if(k==t/12||k==t/6||k==h){
                for(int f:{0,1,3}){
                    double r=real[f]/nbest[f];
                    use+=r;
                }
            }
        }
        out[0]=energy; out[1]=vs/denom;
        out[2]=1+brier/B;out[3]=zero;out[4]=uncovered/B;
        out[5]=log01/B;out[6]=log1/B;out[7]=log5/B;
        out[8]=5*crps/num;out[9]=5*gap4/(t-t/6+1);out[10]=sq/num/B;
        out[11]=100*use/9;out[12]=(jv*jr/ties-.5*jv*jv)/20;
    }
    return 0;
}
