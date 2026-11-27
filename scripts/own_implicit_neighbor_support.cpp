#include <cmath>
#include <cstdint>
#include <vector>

extern "C" void neighbor_support(int users, int movies, const uint64_t* offsets,
    const uint16_t* history, const int64_t* query_offsets, const int32_t* order,
    const uint16_t* query_movie, const uint16_t* neighbors, const float* similarity,
    const float* weights, float* effect, uint8_t* counts) {
    std::vector<int> seen(movies, -1);
    for (int u = 0; u < users; ++u) {
        if (query_offsets[u] == query_offsets[u+1]) continue;
        for (auto j = offsets[u]; j < offsets[u+1]; ++j) seen[history[j]-1] = u;
        for (auto j = query_offsets[u]; j < query_offsets[u+1]; ++j) {
            const int row = order[j], first = 64*(query_movie[row]-1);
            int count = 0;
            float sum = 0;
            for (int k = first; k < first+64; ++k) {
                if (similarity[k] == 0 || seen[neighbors[k]] != u) continue;
                ++count;
                sum += weights[k];
            }
            counts[row] = count;
            effect[row] = count ? sum/std::sqrt(float(count)) : 0;
        }
    }
}
