// Certify a submitted character table via the center of the group algebra.
// Input integers encode powers of a primitive root in Z[X]/Phi_e(X).
// No PARI functions or character-construction algorithm are used by this test.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <vector>
using namespace std;
using Int = int64_t;
using Wide = __int128_t;
#ifdef NDEBUG
#error "This checker requires assertions."
#endif
static inline void reduce(Wide *p, int d, const Int *phi){
    for(int i=2*d-2;i>=d;--i){
        auto a=p[i];
        if(a!=0)for(int j=0;j<d;j++) p[i-d+j]-=a*phi[j];
    }
}
// cls, inverse and square refer to class indices. The multiplication
// table has already been constructed as a quotient of a space group.
extern "C" void certify_center(Int n,Int k,Int d,const Int*tab,const Int*cls,
                   const Int*degreeAndValues,const Int*fs,const Int*phi){
    assert(1<=n && n<=576 && 1<=k && k<=120 && 1<=d && d<=32);
    assert(cls[0]==0 && phi[d]==1);
    for(int i=0;i<d;i++)assert(abs(phi[i])<=2);
    for(int j=0;j<k*k*d;j++)assert(abs(degreeAndValues[j])<=32);
    // Below the six input bounds give |unreduced coefficient| < 2^42.
    // Each high-degree elimination increases the maximum by at most
    // a factor 3, and there are at most 31 of them. Wide is signed 128 bit.
    vector<int> sz(k),inv(n,-1),sq(k,-1),rev(k,-1),rep(k,-1);
    for(int g=0;g<n;g++){
        assert(cls[g]>=0 && cls[g]<k);
        sz[cls[g]]++;rep[cls[g]]=g;
        assert(tab[g]==g && tab[g*n]==g);
        for(int h=0;h<n;h++){
            assert(0<=tab[g*n+h] && tab[g*n+h]<n);
            if(tab[g*n+h]==0){assert(inv[g]==-1 && tab[h*n+g]==0);inv[g]=h;}
        }
        assert(inv[g]>=0);
    }
    assert(sz[0]==1);
    for(int j=0;j<k;j++){
        assert(rep[j]>=0);
        int a=rep[j],num=0;
        vector<int> orbit(n);
        for(int g=0;g<n;g++){
            int b=tab[tab[g*n+a]*n+inv[g]];
            assert(cls[b]==j);
            if(!orbit[b]){orbit[b]=1;num++;}
        }
        assert(num==sz[j]);
        rev[j]=cls[inv[a]];sq[j]=cls[tab[a*n+a]];
    }
    // M_ijk = number of ordered pairs in C_i x C_j whose product is in C_k.
    vector<int> mult(k*k*k);
    for(int g=0;g<n;g++)for(int h=0;h<n;h++){
        int j=cls[g],l=cls[h],r=cls[tab[g*n+h]];
        mult[(j*k+l)*k+r]++;
        assert(rev[j]==cls[inv[g]] && sq[j]==cls[tab[g*n+g]]);
    }
    vector<vector<pair<int,int>>> support(k*k);
    for(int a=0;a<k;a++)for(int b=0;b<k;b++){
        int count=0;
        for(int r=0;r<k;r++){
            int u=mult[(a*k+b)*k+r];
            assert(u==mult[(b*k+a)*k+r] && u%sz[r]==0);
            if(u)support[a*k+b].emplace_back(r,u);
            count+=u;
        }
        assert(count==sz[a]*sz[b]);
    }
    int sum=0;
    for(int t=0;t<k;t++){
        auto v=degreeAndValues+t*k*d;
        Int D=v[0];assert(D>=1&&D<=32);sum+=D*D;
        for(int q=1;q<d;q++)assert(v[q]==0);
        // Distinct normalized central characters (the class sizes cancel).
        for(int u=0;u<t;u++){
            auto y=degreeAndValues+u*k*d;
            bool different=false;
            for(int j=0;j<k*d;j++)if(v[j]*y[0]!=y[j]*D){different=true;break;}
            assert(different);
        }
        assert(-1<=fs[t]&&fs[t]<=1);
        Wide norm[64]={},indicator[64]={};
        for(int a=0;a<k;a++){
            auto x=v+a*d;
            for(int i=0;i<d;i++)indicator[i]+=sz[a]*v[sq[a]*d+i];
            for(int i=0;i<d;i++)if(x[i])for(int j=0;j<d;j++)
                norm[i+j]+=sz[a]*x[i]*v[rev[a]*d+j];
            // K_a K_b = sum_r (M_abr/|C_r|) K_r. A central character
            // takes K_a to |C_a| chi(a)/D. Multiply by D^2.
            for(int b=a;b<k;b++){
                auto y=v+b*d;
                Wide poly[64]={};
                for(int i=0;i<d;i++)if(x[i])for(int j=0;j<d;j++)
                    poly[i+j]+=x[i]*y[j]*sz[a]*sz[b];
                for(auto [r,c]:support[a*k+b])
                    for(int j=0;j<d;j++)poly[j]-=D*c*v[r*d+j];
                reduce(poly,d,phi);
                for(int j=0;j<d;j++)assert(poly[j]==0);
            }
        }
        reduce(norm,d,phi);
        for(int j=0;j<d;j++){
            assert(norm[j]==(j==0?n:0));
            assert(indicator[j]==(j==0?n*fs[t]:0));
        }
    }
    assert(sum==n);
}
