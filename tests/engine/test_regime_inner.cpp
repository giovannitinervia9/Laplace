// The inner passes of a two-state hidden Markov model (regime2) against mpmath: the value, gradient and observed
// Hessian of F = -log L, with L the sum over all state paths (tools/reference/engine_regime_inner.py), and the
// refusals of the regime step.

#include "regime_common.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

using namespace regime_test;

TEST_CASE("engine regime2: value, gradient and observed Hessian against the sum over paths") {
  const le::row_model m = le::build_row_model(regime_reference_spec(), poisson_mixture::n_params);
  const int N = m.n_coordinates();
  std::vector<double> x;
  double F = 0.0;
  std::vector<double> g(N, 0.0), H(static_cast<std::size_t>(N) * N, 0.0);
  for (const auto& c : read_csv("engine_regime_inner.csv")) {
    const double v = hex(c[3]) + hex(c[4]);
    if (c[0] == "x") x.push_back(hex(c[3]));
    if (c[0] == "F") F = v;
    if (c[0] == "g") g[std::stoi(c[1])] = v;
    if (c[0] == "H") {
      const int i = std::stoi(c[1]), j = std::stoi(c[2]);
      H[static_cast<std::size_t>(i) * N + j] = H[static_cast<std::size_t>(j) * N + i] = v;
    }
  }
  REQUIRE(static_cast<int>(x.size()) == N);
  const le::row_assembly a = run(m, x, le::row_quantity::observed_information);
  const std::vector<double> Hm = dense_information(m, a);
  double gs = 0.0, hs = 0.0, ge = 0.0, he = 0.0;
  for (int i = 0; i < N; ++i) gs = std::max(gs, std::abs(g[i]));
  for (double v : H) hs = std::max(hs, std::abs(v));
  for (int i = 0; i < N; ++i) ge = std::max(ge, std::abs(a.gradient[i] - g[i]) / gs);
  for (std::size_t k = 0; k < H.size(); ++k) he = std::max(he, std::abs(Hm[k] - H[k]) / hs);
  const double fe = std::abs(a.value - F) / std::abs(F);
  MESSAGE("MEASURE regime2 inner: F " << a.value << " error " << fe << "; gradient " << ge << " of " << gs
                                      << "; Hessian " << he << " of " << hs);
  // measured on gcc: F 0, gradient 2.4e-16, Hessian 9.6e-17
  CHECK(fe <= 1e-15);
  CHECK(ge <= 2e-15);
  CHECK(he <= 1e-15);
}

TEST_CASE("engine regime2: refusals") {
  le::row_model_spec s = regime_reference_spec();
  SUBCASE("a score power") {
    s.reduction.recursion.score_power = 0.5;
    CHECK_THROWS_AS(le::build_row_model(s, poisson_mixture::n_params), std::invalid_argument);
  }
  SUBCASE("a design on the state's predictor") {
    s.design.push_back(le::design_column(2, std::vector<double>(s.y.size(), 1.0), 4));
    CHECK_THROWS_AS(le::build_row_model(s, poisson_mixture::n_params), std::invalid_argument);
  }
  SUBCASE("the state's predictor feeding a component's mean") {
    s.param_value = {2, 5, 4};
    const le::row_model m = le::build_row_model(s, poisson_mixture::n_params);
    CHECK_THROWS_AS(run(m, std::vector<double>(m.n_coordinates(), 0.1), le::row_quantity::value),
                    std::invalid_argument);
  }
  SUBCASE("the expected information") {
    const le::row_model m = le::build_row_model(s, poisson_mixture::n_params);
    CHECK_THROWS_AS(run(m, std::vector<double>(m.n_coordinates(), 0.1), le::row_quantity::expected_information),
                    std::invalid_argument);
  }
}
