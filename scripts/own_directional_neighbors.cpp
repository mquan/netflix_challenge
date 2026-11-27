#include <cmath>
#include <cstdint>
#include <cstdlib>

extern "C" void directional_neighbors(int queries, const uint64_t* offsets, const uint16_t* items,
    const uint16_t* days, const uint8_t* stars, const uint32_t* signatures,
    const double* totals, const double* counts, const uint32_t* user,
    const uint16_t* target, const uint16_t* date, float* output) {
    double similarity[33];
    for (int h=0; h<=32; ++h) similarity[h]=std::exp(-.38*h);
    for (int q=0; q<queries; ++q) {
        double mass[3]{}, local[3]{}, total[3]{}, exposure[3]{};
        double overall=0;
        int n=0;
        for (uint64_t j=offsets[user[q]]; j<offsets[user[q]+1]; ++j) {
            int m=items[j];
            if (m==target[q]) continue;
            int lag=int(days[j])-int(date[q]);
            int k=(lag>0)-(lag<0)+1;
            double time=30./(30.+std::abs(lag));
            double weight=time*similarity[__builtin_popcount(signatures[m]^signatures[target[q]])];
            double r=stars[j]-(totals[m]-stars[j]+35)/(counts[m]+9);
            total[k]+=time*r; exposure[k]+=time;
            local[k]+=weight*r; mass[k]+=weight;
            overall+=r; ++n;
        }
        for (int k=0; k<3; ++k) {
            double baseline=(total[k]+8*overall/(n+8))/(exposure[k]+8);
            output[9*q+3*k]=(local[k]-mass[k]*baseline)/(mass[k]+.15);
            output[9*q+3*k+1]=baseline-overall/(n+8);
            output[9*q+3*k+2]=mass[k]/(mass[k]+.15);
        }
    }
}
