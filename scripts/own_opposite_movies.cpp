#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

extern "C" void opposite_movies(int queries, const uint64_t* offsets, const uint16_t* items,
    const uint16_t* days, const uint8_t* stars, const uint32_t* signatures,
    const double* totals, const double* counts, const uint32_t* user,
    const uint16_t* target, const uint16_t* date, float* output) {
    double weights[33];
    for (int h=0; h<=32; ++h) weights[h]=std::exp(-.40*h);
    for (int q=0; q<queries; ++q) {
        double mass[4]{}, sum[4]{}, personal=0;
        int n=0;
        for (uint64_t j=offsets[user[q]]; j<offsets[user[q]+1]; ++j) {
            int m=items[j];
            if (m==target[q]) continue;
            int h=__builtin_popcount(signatures[m]^signatures[target[q]]);
            int k=2*(std::abs(int(days[j])-int(date[q]))<=60);
            double r=stars[j]-(totals[m]-stars[j]+35)/(counts[m]+9);
            mass[k]+=weights[h]; sum[k]+=r*weights[h];
            mass[k+1]+=weights[32-h]; sum[k+1]+=r*weights[32-h];
            ++n; personal+=r;
        }
        for (int k=0; k<4; ++k) {
            output[8*q+2*k]=(sum[k]-mass[k]*personal/(n+8))/(mass[k]+.12);
            output[8*q+2*k+1]=mass[k]/(mass[k]+.12);
        }
    }
}
