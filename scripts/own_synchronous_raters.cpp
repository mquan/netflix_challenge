// Retrieve users who independently rated several of the same movies on the same dates.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

extern "C" void sync_features(int users,int movies,int nq,const int* off,const int* user,
    const int16_t* item,const int16_t* day,const int8_t* star,const int* qu,const int16_t* qi,
    const int16_t* qd,float* output) {
    int n=off[users], days=1+*std::max_element(day,day+n);
    auto key=[&](int r){return int(item[r])*days+day[r];};
    std::vector<int> index(movies*days+1), rows(n);
    for(int r=0;r<n;++r)++index[key(r)+1];
    for(size_t i=1;i<index.size();++i)index[i]+=index[i-1];
    {
        auto next=index;
        for(int r=0;r<n;++r)rows[next[key(r)]++]=r;
    }
    std::vector<int> qoff(users+1), qrows(nq);
    for(int j=0;j<nq;++j)++qoff[qu[j]+1];
    for(int u=0;u<users;++u)qoff[u+1]+=qoff[u];
    auto nextq=qoff;
    for(int j=0;j<nq;++j)qrows[nextq[qu[j]]++]=j;
    std::vector<int> last(users,-1), hits(users), contacts;
    std::vector<float> squared(users), rarity(users), avg(users);
    for(int u=0;u<users;++u){
        double sum=18;for(int r=off[u];r<off[u+1];++r)sum+=star[r];
        avg[u]=sum/(5+off[u+1]-off[u]);
    }
    for(int u=0;u<users;++u){
        if(qoff[u]==qoff[u+1])continue;
        contacts.clear();
        for(int r=off[u];r<off[u+1];++r){
            int k=key(r),count=index[k+1]-index[k];
            if(count<2||count>20)continue;
            for(int j=index[k];j<index[k+1];++j){
                int p=rows[j],v=user[p];
                if(v==u)continue;
                if(last[v]!=u){last[v]=u;contacts.push_back(v);hits[v]=0;rarity[v]=squared[v]=0;}
                ++hits[v];rarity[v]+=1/std::sqrt(float(count-1));
                float d=star[r]-star[p];squared[v]+=d*d;
            }
        }
        for(int j=qoff[u];j<qoff[u+1];++j){
            int query=qrows[j],m=qi[query];
            std::array<double,4> mass{},raw{},centered{};
            for(int v:contacts){
                if(hits[v]<2)continue;
                auto pos=std::lower_bound(item+off[v],item+off[v+1],m);
                if(pos==item+off[v+1]||*pos!=m)continue;
                int r=int(pos-item);
                float affinity=std::min(8.f,rarity[v])*std::min(8.f,rarity[v])/(1+squared[v]/hits[v]);
                float near=1/(1+std::abs(day[r]-qd[query])/7.f);
                float weights[]={affinity,affinity*near,hits[v]>=4?affinity:0.f,
                                 hits[v]>=3&&squared[v]<=.25f*hits[v]?affinity:0.f};
                for(int k=0;k<4;++k){
                    mass[k]+=weights[k];raw[k]+=weights[k]*star[r];
                    centered[k]+=weights[k]*(star[r]-avg[v]+avg[u]);
                }
            }
            for(int k=0;k<4;++k){
                auto out=output+int64_t(query)*12+3*k;
                out[0]=mass[k]/(3+mass[k]);
                out[1]=raw[k]/(3+mass[k]);out[2]=centered[k]/(3+mass[k]);
            }
        }
    }
}
