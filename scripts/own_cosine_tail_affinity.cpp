#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

// Local frequencies of unexpectedly low and high ratings, relative to each user's base rates.
extern "C" void cosine_tails(int queries, const uint64_t* offsets, const uint16_t* items,
    const uint16_t* days, const uint8_t* stars, const uint32_t* packed,
    const double* totals, const double* counts, const uint32_t* users,
    const uint16_t* target, const uint16_t* date, float* output) {
    const auto* coords=reinterpret_cast<const signed char*>(packed);
    for (int q=0; q<queries; ++q) {
        double mass[2]{}, cumulative[2][4]{}, user[4]{};
        int n=0;
        const auto* v=coords+16*target[q];
        for (auto j=offsets[users[q]]; j<offsets[users[q]+1]; ++j) {
            int m=items[j];
            if (m==target[q]) continue;
            const auto* h=coords+16*m;
            int dot=0;
            for (int k=0; k<16; ++k) dot+=int(v[k])*int(h[k]);
            double s=(1+std::clamp(dot/(127.*127.),-1.,1.))*.5;
            double w=s*s; w*=w; w*=w;
            int band=std::abs(int(days[j])-int(date[q]))<=60;
            double r=stars[j]-(totals[m]-stars[j]+35)/(counts[m]+9);
            ++n; mass[band]+=w;
            for (int k=0; k<4; ++k) {
                double hit=r>(k-1.5)*.8;
                user[k]+=hit; cumulative[band][k]+=w*hit;
            }
        }
        for (int band=0; band<2; ++band) {
            for (int k=0; k<4; ++k)
                output[10*q+5*band+k]=(cumulative[band][k]-mass[band]*user[k]/std::max(1,n))/(mass[band]+.18);
            output[10*q+5*band+4]=mass[band]/(mass[band]+.18);
        }
    }
}
