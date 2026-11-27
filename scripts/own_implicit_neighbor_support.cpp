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

extern "C" void explicit_signals(int users, int movies, double mean,
    const uint64_t* train_offsets, const uint16_t* items, const uint16_t* days,
    const uint8_t* ratings, const int64_t* query_offsets, const int32_t* order,
    const uint16_t* query_item, const uint16_t* query_day, const uint16_t* neighbors,
    const float* similarity, const float* weights, float* full, float* same_day,
    float* below_mean, float* direction) {
    std::vector<double> sums(movies, 0);
    std::vector<int> counts(movies, 0);
    for (uint64_t j = 0; j < train_offsets[users]; ++j) {
        sums[items[j]-1] += ratings[j]-mean;
        ++counts[items[j]-1];
    }
    std::vector<float> movie_bias(movies), residual(movies);
    std::vector<int> rated(movies, -1), day(movies);
    for (int m = 0; m < movies; ++m) movie_bias[m] = sums[m]/(25+counts[m]);
    for (int u = 0; u < users; ++u) {
        if (query_offsets[u] == query_offsets[u+1]) continue;
        const auto first = train_offsets[u], end = train_offsets[u+1];
        double sum = 0;
        for (auto j = first; j < end; ++j) sum += ratings[j]-mean-movie_bias[items[j]-1];
        const float bias = sum/(10+end-first);
        for (auto j = first; j < end; ++j) {
            const int m = items[j]-1;
            rated[m] = u;
            day[m] = days[j];
            residual[m] = ratings[j]-mean-movie_bias[m]-bias;
        }
        for (auto j = query_offsets[u]; j < query_offsets[u+1]; ++j) {
            const int row = order[j], start = 64*(query_item[row]-1);
            int n = 0;
            float total = 0, today = 0, negative = 0, signed_time = 0;
            for (int k = start; k < start+64; ++k) {
                const int m = neighbors[k];
                if (!similarity[k] || rated[m] != u) continue;
                ++n;
                const float v = weights[k]*residual[m];
                total += v;
                if (day[m]==query_day[row]) today += v;
                else signed_time += day[m]<query_day[row] ? v : -v;
                if (residual[m]<0) negative += v;
            }
            const float norm = n ? 1/std::sqrt(float(n)) : 0;
            full[row] = norm*total;
            same_day[row] = norm*today;
            below_mean[row] = norm*negative;
            direction[row] = norm*signed_time;
        }
    }
}
