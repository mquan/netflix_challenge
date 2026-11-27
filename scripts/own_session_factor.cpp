// Factorize star ratings with a separate transductive embedding for each day's movie set.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

constexpr int width = 64;
using Vector = std::array<float, width>;
extern "C" void session_fit(int users, int movies, int queries, int epochs, int ordinal,
    const int* offsets, const int16_t* item, const int16_t* day, const int8_t* rating,
    const int* qu, const int16_t* qi, const int16_t* qd, float* predictions) {
    std::vector<Vector> person(users), movie(movies), implicit(movies);
    std::vector<float> user_bias(users), movie_bias(movies), era(movies*64), scale(users);
    std::vector<int> query_offsets(users+1), query_order(queries);
    for(int j=0;j<queries;++j) ++query_offsets[qu[j]+1];
    std::partial_sum(query_offsets.begin(),query_offsets.end(),query_offsets.begin());
    auto cursor=query_offsets;
    for(int j=0;j<queries;++j) query_order[cursor[qu[j]]++]=j;
    std::vector<int> events, first(users+1), starts;
    events.reserve(offsets[users]+queries);
    auto date=[&](int e){return e>=0?day[e]:qd[~e];};
    auto film=[&](int e){return e>=0?item[e]:qi[~e];};
    for(int u=0;u<users;++u){
        first[u]=int(starts.size());
        auto lo=events.size();
        for(int r=offsets[u];r<offsets[u+1];++r) events.push_back(r);
        for(int j=query_offsets[u];j<query_offsets[u+1];++j) events.push_back(~query_order[j]);
        std::sort(events.begin()+lo,events.end(),[&](int a,int b){
            return date(a)==date(b)?a<b:date(a)<date(b);
        });
        for(auto j=lo;j<events.size();++j)
            if(j==lo||date(events[j])!=date(events[j-1])) starts.push_back(int(j));
    }
    first[users]=int(starts.size()); starts.push_back(int(events.size()));
    std::vector<float> daily(starts.size());
    std::mt19937 rng(20261127);
    std::normal_distribution<float> noise(0,.035);
    for(auto& v:movie) for(float& x:v)x=noise(rng);
    for(auto& v:person) for(float& x:v)x=noise(rng);
    std::vector<int> order(users);
    std::iota(order.begin(),order.end(),0);
    const std::array<float,4> thresholds={1.55f,2.55f,3.48f,4.45f};
    // The ordinal arm fits a common latent location and a user-specific positive scale.
    for(int ep=0;ep<=epochs;++ep){
        bool scoring=ep==epochs;
        std::shuffle(order.begin(),order.end(),rng);
        float lr=.009f*std::pow(.979f,ep);
        for(int u:order){
            for(int s=first[u];s<first[u+1];++s){
                int lo=starts[s], hi=starts[s+1], n=hi-lo;
                float norm=1/std::sqrt(float(n));
                Vector pooled{},gradient{};
                for(int h=lo;h<hi;++h){
                    const auto& v=implicit[film(events[h])];
                    for(int k=0;k<width;++k) pooled[k]+=v[k];
                }
                for(float& x:pooled)x*=norm;
                int off=rng()%n;
                for(int z=0;z<n;++z){
                    int r=events[lo+(off+z)%n];
                    if((r<0)!=scoring)continue;
                    int m=film(r), d=date(r);
                    float location=3.6f+user_bias[u]+movie_bias[m]+daily[s]+era[m*64+d/64];
                    Vector state;
                    for(int k=0;k<width;++k){
                        state[k]=person[u][k]+pooled[k];
                        location+=state[k]*movie[m][k];
                    }
                    float prediction=location, deriv=0, spread_grad=0;
                    if(ordinal){
                        float precision=1.85f*std::exp(scale[u]);
                        prediction=1;
                        for(int t=0;t<4;++t){
                            float a=(location-thresholds[t])*precision;
                            float p=1/(1+std::exp(-std::clamp(a,-18.f,18.f)));
                            prediction+=p;
                            if(!scoring){
                                float e=float(rating[r]>t+1)-p;
                                deriv+=.65f*precision*e;
                                spread_grad+=.65f*a*e;
                            }
                        }
                    }
                    if(scoring){predictions[~r]=prediction;continue;}
                    if(!ordinal)deriv=rating[r]-location;
                    user_bias[u]+=lr*(deriv-.025f*user_bias[u]);
                    movie_bias[m]+=lr*(deriv-.025f*movie_bias[m]);
                    daily[s]+=.45f*lr*(deriv-.20f*daily[s]);
                    auto& period=era[m*64+d/64];
                    period+=.5f*lr*(deriv-.10f*period);
                    if(ordinal)scale[u]=std::clamp(scale[u]+.15f*lr*(spread_grad-.2f*scale[u]),-.95f,1.f);
                    for(int k=0;k<width;++k){
                        float q=movie[m][k],g=deriv*q;
                        person[u][k]+=lr*(g-.035f*person[u][k]);
                        movie[m][k]+=lr*(deriv*state[k]-.035f*q);
                        gradient[k]+=g;
                    }
                }
                if(!scoring)for(int h=lo;h<hi;++h){
                    auto& v=implicit[film(events[h])];
                    for(int k=0;k<width;++k)v[k]+=.35f*lr*(norm*gradient[k]-.08f*v[k]);
                }
            }
        }
        if(!scoring){std::printf("epoch %d/%d\n",ep+1,epochs);std::fflush(stdout);}
    }
}
