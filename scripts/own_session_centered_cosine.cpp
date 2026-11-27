#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

// Exclude each historical observation from both its day and its personal prior.
extern "C" void session_centered(int queries, const uint64_t* offsets, const uint16_t* items,
    const uint16_t* days, const uint8_t* stars, const uint32_t* packed,
    const double* totals, const double* counts, const uint32_t* users,
    const uint16_t* target, const uint16_t* date, float* output) {
    const auto* coordinates=reinterpret_cast<const signed char*>(packed);
    std::vector<double> day_sum(65536);
    std::vector<int> day_count(65536), stamp(65536,-1);
    for (int q=0; q<queries; ++q) {
        const auto begin=offsets[users[q]], end=offsets[users[q]+1];
        const auto* v=coordinates+16*target[q];
        double user_sum=0;
        int n=0;
        for (auto j=begin; j<end; ++j) {
            int m=items[j], d=days[j];
            if (m==target[q]) continue;
            if (stamp[d]!=q) {
                stamp[d]=q; day_count[d]=0; day_sum[d]=0;
            }
            double r=stars[j]-(totals[m]-stars[j]+35)/(counts[m]+9);
            day_sum[d]+=r; ++day_count[d]; user_sum+=r; ++n;
        }
        double local[3]{}, mass[3]{}, context[3]{};
        for (auto j=begin; j<end; ++j) {
            int m=items[j], d=days[j];
            if (m==target[q]) continue;
            double r=stars[j]-(totals[m]-stars[j]+35)/(counts[m]+9);
            double prior=(user_sum-r)/(n+7);
            double baseline=(day_sum[d]-r+5*prior)/(day_count[d]+4);
            const auto* h=coordinates+16*m;
            int dot=0;
            for (int k=0; k<16; ++k) dot+=int(h[k])*int(v[k]);
            double s=(1.+std::clamp(dot/(127.*127.),-1.,1.))*.5;
            double w=s*s; w*=w; w*=w;
            int lag=std::abs(d-int(date[q]));
            int band=lag==0 ? 0 : lag<=60 ? 1 : 2;
            local[band]+=w*(r-baseline);
            context[band]+=w*(baseline-prior);
            mass[band]+=w;
        }
        for (int k=0; k<3; ++k) {
            double denom=mass[k]+.18;
            output[9*q+3*k]=local[k]/denom;
            output[9*q+3*k+1]=context[k]/denom;
            output[9*q+3*k+2]=mass[k]/denom;
        }
    }
}
