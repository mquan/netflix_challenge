#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

extern "C" void exact_affinity(int queries, const uint64_t* offsets, const uint16_t* items,
    const uint16_t* days, const uint8_t* stars, const uint32_t* packed,
    const double* totals, const double* counts, const uint32_t* users,
    const uint16_t* target, const uint16_t* date, float* output) {
    // Sixteen signed bytes per movie. Byte access may alias any storage type.
    const auto* coordinates=reinterpret_cast<const signed char*>(packed);
    for (int q=0; q<queries; ++q) {
        const auto* target_vector=coordinates+16*target[q];
        double mass[3]{}, local[3]{}, personal=0;
        int n=0;
        for (uint64_t j=offsets[users[q]]; j<offsets[users[q]+1]; ++j) {
            int m=items[j];
            if (m==target[q]) continue;
            const auto* v=coordinates+16*m;
            int dot=0;
            for (int k=0; k<16; ++k) dot+=int(target_vector[k])*int(v[k]);
            double cosine=std::clamp(dot/(127.*127.),-1.,1.);
            double s=(1.+cosine)*.5;
            double w=s*s; w*=w; w*=w;
            double r=stars[j]-(totals[m]-stars[j]+35)/(counts[m]+9);
            int days_apart=std::abs(int(days[j])-int(date[q]));
            int band=days_apart==0 ? 0 : days_apart<=60 ? 1 : 2;
            local[band]+=w*r; mass[band]+=w;
            personal+=r; ++n;
        }
        for (int k=0; k<3; ++k) {
            output[6*q+2*k]=(local[k]-mass[k]*personal/(n+8))/(mass[k]+.18);
            output[6*q+2*k+1]=mass[k]/(mass[k]+.18);
        }
    }
}
