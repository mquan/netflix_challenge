#include <cmath>
#include <cstdint>
#include <vector>

extern "C" void neighbor_support(int users, int movies, const uint64_t* offsets,
    const uint16_t* history, const int64_t* query_offsets, const int32_t* order,
    const uint16_t* query_movie, const uint16_t* neighbors, const float* similarity,
    const float* weights, float* effect, uint8_t* counts,
    const uint64_t* train_offsets, const uint16_t* train_items, const uint16_t* train_days,
    const uint16_t* query_day, float* address_only, float* same_day, float* direction, float* adjacent) {
    std::vector<int> seen(movies, -1);
    std::vector<int> rated(movies, -1), day(movies, -1);
    for (int u = 0; u < users; ++u) {
        if (query_offsets[u] == query_offsets[u+1]) continue;
        for (auto j = offsets[u]; j < offsets[u+1]; ++j) seen[history[j]-1] = u;
        for (auto j = train_offsets[u]; j < train_offsets[u+1]; ++j) {
            rated[train_items[j]-1] = u;
            day[train_items[j]-1] = train_days[j];
        }
        for (auto j = query_offsets[u]; j < query_offsets[u+1]; ++j) {
            const int row = order[j], first = 64*(query_movie[row]-1);
            int count = 0;
            float sum = 0, hidden_sum = 0, day_sum = 0, direction_sum = 0, adjacent_sum = 0;
            for (int k = first; k < first+64; ++k) {
                if (similarity[k] == 0 || seen[neighbors[k]] != u) continue;
                ++count;
                sum += weights[k];
                if (rated[neighbors[k]] != u) hidden_sum += weights[k];
                else {
                    const int distance = int(query_day[row]) - day[neighbors[k]];
                    if (distance == 0) day_sum += weights[k];
                    else {
                        direction_sum += distance > 0 ? weights[k] : -weights[k];
                        if (std::abs(distance) <= 7) adjacent_sum += weights[k];
                    }
                }
            }
            counts[row] = count;
            const float norm = count ? 1/std::sqrt(float(count)) : 0;
            effect[row] = sum*norm;
            address_only[row] = hidden_sum*norm;
            same_day[row] = day_sum*norm;
            direction[row] = direction_sum*norm;
            adjacent[row] = adjacent_sum*norm;
        }
    }
}
