// Simulated responses of hidden Markov chains of two and three states over Poisson emissions.
#include "regime_k_common.hpp"
#include "simulated_series_common.hpp"

#include <vector>

namespace {
using namespace simulated_series_test;
constexpr double draw_bound = 1e-12;
}  // namespace

TEST_CASE("engine simulated chain: a hidden Markov chain of two states") {
  const auto d = regime_k_test::read_data("engine_regime_inner_data.csv");
  const auto s = regime_test::regime_spec(d.series, d.t, d.x, d.y);
  std::vector<double> x = {0.1, 0.25, 1.4, 0.35, 1.5};
  for (int r = 0; r < s.n_groups; ++r) x.push_back(0.1 - 0.05 * r);
  check_draws<regime_test::regime_distribs, regime_test::poisson_mixture>(
      "two states", s, regime_test::poisson_mixture::n_params, x, 307u, 0u, draw_bound);
}

TEST_CASE("engine simulated chain: a hidden Markov chain of three states") {
  const auto s = regime_k_test::regime_k_spec(3, regime_k_test::read_data("engine_regime_k3_inner_data.csv"));
  std::vector<double> x = {0.1, 0.2, 1.0, 0.1, 2.0, -0.1, 1.5, 2.0, 1.2, 1.8, 2.2, 1.4};
  for (int r = 0; r < s.n_groups; ++r) x.push_back(0.1 - 0.05 * r);
  check_draws<regime_k_test::regime3_distribs, regime_k_test::poisson_mixture3>(
      "three states", s, regime_k_test::poisson_mixture3::n_params, x, 311u, 0u, draw_bound);
}
