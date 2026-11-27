#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

extern "C" void multiscale_affinity(int queries, const uint64_t* offsets, const uint16_t* items,
    const uint16_t* days, const uint8_t* stars, const uint32_t* packed,
    const double* totals, const double* counts, const uint32_t* users,
    const uint16_t* target, const uint16_t* date, float* output) {
    const auto* coords=reinterpret_cast<const signed char*>(packed);
    for (int q=0; q<queries; ++q) {
        const auto* v=coords+48*target[q];
        double mass[4]{}, sum[4]{}, total=0;
        int n=0;
        for (auto j=offsets[users[q]]; j<offsets[users[q]+1]; ++j) {
            int m=items[j];
            if (m==target[q]) continue;
            const auto* h=coords+48*m;
            double r=stars[j]-(totals[m]-stars[j]+35)/(counts[m]+9);
            int dt=std::abs(int(days[j])-int(date[q]));
            double near=45./(45.+dt);
            for (int scale=0; scale<2; ++scale) {
                int first=scale ? 32 : 0, last=scale ? 48 : 32;
                int dot=0;
                for (int k=first; k<last; ++k) dot+=int(v[k])*int(h[k]);
                double cosine=std::clamp(dot/(127.*127.),-1.,1.);
                double s=(1.+cosine)*.5;
                double w=s*s; w*=w; w*=w;
                int ix=2*scale;
                mass[ix]+=near*w; sum[ix]+=near*w*r;
                mass[ix+1]+=(1.-near)*w; sum[ix+1]+=(1.-near)*w*r;
            }
            total+=r; ++n;
        }
        for (int k=0; k<4; ++k) {
            output[8*q+2*k]=(sum[k]-mass[k]*total/(n+8))/(mass[k]+.18);
            output[8*q+2*k+1]=mass[k]/(mass[k]+.18);
        }
    }
}
