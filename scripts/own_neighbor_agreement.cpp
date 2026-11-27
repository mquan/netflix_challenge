#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

struct Moments {
    int n = 0;
    double sum = 0, squared = 0, extreme = 0;
};

extern "C" void neighbor_agreement(int queries, const uint64_t* offsets, const uint16_t* items,
    const uint16_t* days, const uint8_t* stars, const uint32_t* signatures,
    const double* totals, const double* counts, const uint32_t* user,
    const uint16_t* target, const uint16_t* date, float* output) {
    for (int q=0; q<queries; ++q) {
        Moments bins[2][33]{};
        double personal=0;
        int n=0;
        for (uint64_t j=offsets[user[q]]; j<offsets[user[q]+1]; ++j) {
            int movie=items[j];
            if (movie==target[q]) continue;
            int h=__builtin_popcount(signatures[movie]^signatures[target[q]]);
            double r=stars[j]-(totals[movie]-stars[j]+35)/(counts[movie]+9);
            int modes=1+(std::abs(int(days[j])-int(date[q]))<=60);
            for (int k=0; k<modes; ++k) {
                auto &b=bins[k][h];
                ++b.n;
                b.sum+=r; b.squared+=r*r;
                b.extreme+=stars[j]==1 || stars[j]==5;
            }
            personal+=r; ++n;
        }
        for (int k=0; k<2; ++k) {
            int taken=0;
            double sum=0, squared=0, extreme=0, distance=0;
            for (int h=0; h<33 && taken<8; ++h) {
                const auto &b=bins[k][h];
                if (!b.n) continue;
                int used=std::min(8-taken,b.n);
                double fraction=double(used)/b.n;
                sum+=fraction*b.sum; squared+=fraction*b.squared; extreme+=fraction*b.extreme;
                distance+=used*h; taken+=used;
            }
            auto out=output+8*q+4*k;
            out[0]=(sum-taken*personal/(n+8))/(taken+3);
            out[1]=(squared-sum*sum/std::max(1,taken))/(taken+3);
            out[2]=extreme/(taken+3);
            out[3]=(16*taken-distance)/(16.*(taken+3));
        }
    }
}
