#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

// Fit two per-user ridge posteriors in the learned movie residual basis.
extern "C" int spectral_predict(int users,int rank,int queries,const int* off,
    const int16_t* item,const int16_t* day,const float* err,const float* basis,
    const int* qu,const int16_t* qi,const int16_t* qd,float* out){
    std::vector<int> qo(users+1), order(queries);
    for(int j=0;j<queries;++j)++qo[qu[j]+1];
    for(int u=0;u<users;++u)qo[u+1]+=qo[u];
    auto cursor=qo;
    for(int j=0;j<queries;++j)order[cursor[qu[j]]++]=j;
    std::vector<float> x,y,gram(rank*rank),rhs(rank);
    std::vector<float> time_weight(4096);
    for(int dt=0;dt<4096;++dt)time_weight[dt]=std::exp(-dt/75.f);
    for(int u=0;u<users;++u){
        if(qo[u]==qo[u+1])continue;
        int lo=off[u],n=off[u+1]-lo;
        if(!n)continue;
        x.resize(n*rank);y.resize(n);
        // Global fit and a local fit centered on the mean date of this user's query slate.
        int center=0;
        for(int j=qo[u];j<qo[u+1];++j)center+=qd[order[j]];
        center/=qo[u+1]-qo[u];
        for(int mode=0;mode<2;++mode){
            for(int j=0;j<n;++j){
                float w=mode?time_weight[std::abs(center-day[lo+j])]:1.f;
                y[j]=w*err[lo+j];
                auto v=basis+int64_t(item[lo+j])*rank;
                for(int k=0;k<rank;++k)x[j*rank+k]=w*v[k];
            }
            cblas_ssyrk(CblasColMajor,CblasUpper,CblasNoTrans,rank,n,1,x.data(),rank,0,gram.data(),rank);
            cblas_sgemv(CblasColMajor,CblasNoTrans,rank,n,1,x.data(),rank,y.data(),1,0,rhs.data(),1);
            for(int k=0;k<rank;++k)gram[k*rank+k]+=mode?45.f:120.f;
            char upper='U';int info=0,nrhs=1;
            sposv_(&upper,&rank,&nrhs,gram.data(),&rank,rhs.data(),&rank,&info);
            if(info)return info;
            for(int j=qo[u];j<qo[u+1];++j){
                int row=order[j];
                out[2*row+mode]=cblas_sdot(rank,rhs.data(),1,basis+int64_t(qi[row])*rank,1);
            }
        }
    }
    return 0;
}
