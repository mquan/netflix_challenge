#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

// Inputs cover complete users; query rows can arrive in arbitrary user order.
extern "C" void dated_neighbors(int queries, const uint64_t* offsets, const uint16_t* items,
    const uint16_t* days, const uint8_t* stars, const uint32_t* signatures,
    const double* totals, const double* counts, const uint32_t* user,
    const uint16_t* target, const uint16_t* date, float* output) {
    double similarity[33];
    for (int i=0; i<=32; ++i)
        similarity[i]=std::exp(-.38*i);
    for (int q=0; q<queries; ++q) {
        double sum[3]={}, mass[3]={}, overall=0;
        int n=0;
        for (uint64_t j=offsets[user[q]]; j<offsets[user[q]+1]; ++j) {
            const int movie=items[j];
            if (movie==target[q]) continue;
            const int distance=std::abs(int(days[j])-int(date[q]));
            const double weight=similarity[__builtin_popcount(signatures[movie]^signatures[target[q]])];
            const double err=stars[j]-(totals[movie]-stars[j]+35)/(counts[movie]+9);
            const int band=distance==0 ? 0 : distance<=60 ? 1 : 2;
            sum[band]+=weight*err;
            mass[band]+=weight;
            overall+=err;
            ++n;
        }
        for (int k=0; k<3; ++k) {
            output[6*q+2*k]=(sum[k]-mass[k]*overall/(n+8))/(mass[k]+.15);
            output[6*q+2*k+1]=mass[k]/(mass[k]+.15);
        }
    }
}
