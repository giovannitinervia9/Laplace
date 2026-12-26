// The probabilities of the states of a hidden Markov chain (unit_law_values) against the sum over all the sequences of
// states of each series.
#pragma once

#include "unit_values_common.hpp"

#include <map>

namespace unit_states_test {
using namespace unit_values_test;

struct state_tables {
  std::vector<double> predicted, filtered, smoothed;  // n x K
};

// gamma[i] is the transition matrix (K x K, by rows) from unit i to the next of its series, l the log-densities (n x K);
// the law of the first state is uniform
inline state_tables enumerate_states(const le::row_model_spec& s, int K, const std::vector<std::vector<double>>& gamma,
                                     const std::vector<double>& l) {
  const auto& r = s.reduction.recursion;
  const std::size_t n = s.y.size();
  std::map<int, std::map<double, int>> series;
  for (std::size_t i = 0; i < n; ++i) series[r.series[i]][r.order[i]] = static_cast<int>(i);
  state_tables t;
  for (auto* v : {&t.predicted, &t.filtered, &t.smoothed}) v->assign(n * K, 0.0);
  for (const auto& entry : series) {
    std::vector<int> unit;
    for (const auto& [time, i] : entry.second) unit.push_back(i);
    // prefixes of length T: the last state, and the probability with the responses before its time and up to it
    const int T = static_cast<int>(unit.size());
    for (int length = 1; length <= T; ++length) {
      int sequences = 1;
      for (int q = 0; q < length; ++q) sequences *= K;
      for (int code = 0; code < sequences; ++code) {
        std::vector<int> state(length);
        for (int q = 0, c = code; q < length; ++q, c /= K) state[q] = c % K;
        double p = 1.0 / K, before = p;
        for (int q = 0; q < length; ++q) {
          if (q > 0) p *= gamma[unit[q - 1]][state[q - 1] * K + state[q]];
          before = p;
          p *= std::exp(l[unit[q] * K + state[q]]);
        }
        t.predicted[unit[length - 1] * K + state[length - 1]] += before;
        t.filtered[unit[length - 1] * K + state[length - 1]] += p;
        if (length == T)
          for (int q = 0; q < T; ++q) t.smoothed[unit[q] * K + state[q]] += p;
      }
    }
  }
  for (auto* v : {&t.predicted, &t.filtered, &t.smoothed})
    for (std::size_t i = 0; i < n; ++i) {
      double total = 0.0;
      for (int k = 0; k < K; ++k) total += (*v)[i * K + k];
      for (int k = 0; k < K; ++k) (*v)[i * K + k] /= total;
    }
  return t;
}

// largest |sum of a row - 1|
inline double row_sum_error(const std::vector<double>& p, int K) {
  double e = 0.0;
  for (std::size_t i = 0; i < p.size(); i += static_cast<std::size_t>(K)) {
    double total = -1.0;
    for (int k = 0; k < K; ++k) total += p[i + k];
    e = std::max(e, std::abs(total));
  }
  return e;
}

inline void check_states(const std::string& name, const le::row_model_spec& s, const le::unit_law_values& v,
                         const std::vector<std::vector<double>>& gamma, double bound,
                         double level_bound) {
  const int K = v.n_components;
  const std::size_t n = s.y.size();
  REQUIRE(v.state_probability.size() == n * K);
  REQUIRE(v.n_levels == K - 1);
  const state_tables t = enumerate_states(s, K, gamma, v.component_log_density);
  check_error(name, "predicted", error_of(v.component_weight, t.predicted), bound);
  check_error(name, "filtered", error_of(v.component_probability, t.filtered), bound);
  check_error(name, "smoothed", error_of(v.state_probability, t.smoothed), bound);
  check_error(name, "sums of the predicted", row_sum_error(v.component_weight, K), 2e-15);
  check_error(name, "sums of the filtered", row_sum_error(v.component_probability, K), 2e-15);
  check_error(name, "sums of the smoothed", row_sum_error(v.state_probability, K), 2e-15);
  std::vector<double> level;
  for (std::size_t i = 0; i < n; ++i)
    for (int k = 0; k + 1 < K; ++k) level.push_back(std::log(t.predicted[i * K + k] / t.predicted[i * K + K - 1]));
  check_error(name, "levels", error_of(v.recursion_level, level), level_bound);
  // at the last unit of a series the two conditions are the same
  const auto& r = s.reduction.recursion;
  for (std::size_t i = 0; i < n; ++i) {
    bool last = true;
    for (std::size_t j = 0; j < n; ++j) last = last && !(r.series[j] == r.series[i] && r.order[j] > r.order[i]);
    for (int k = 0; k < K && last; ++k) CHECK(v.state_probability[i * K + k] == v.component_probability[i * K + k]);
  }
}

// 13 units in two series of 8 and 5, given out of order; x between -1 and 1
struct short_series {
  std::vector<int> series;
  std::vector<double> t, x, y;
  short_series() {
    const double count[13] = {1, 0, 7, 5, 2, 6, 0, 1, 4, 9, 1, 3, 2};
    for (int q = 0; q < 13; ++q) {
      const int p = (5 * q + 3) % 13;
      series.push_back(p < 8 ? 0 : 1);
      t.push_back(p < 8 ? p : p - 8);
      x.push_back(std::sin(1.0 + 2.0 * p));
      y.push_back(count[p]);
    }
  }
};
}  // namespace unit_states_test
