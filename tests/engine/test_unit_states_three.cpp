// The predicted, filtered and smoothed probabilities of a hidden Markov chain of three states.
#include "regime_k_common.hpp"
#include "unit_states_common.hpp"

namespace {
using namespace unit_states_test;

// the transition matrix by rows from the coefficients gamma_jk, k other than j, by rows
std::vector<double> matrix_of(const std::vector<double>& g) {
  std::vector<double> G(9);
  for (int j = 0, e = 0; j < 3; ++j) {
    double total = 0.0;
    for (int k = 0; k < 3; ++k) total += G[3 * j + k] = k == j ? 1.0 : std::exp(-g[e++]);
    for (int k = 0; k < 3; ++k) G[3 * j + k] /= total;
  }
  return G;
}
}  // namespace

TEST_CASE("engine unit states: three states") {
  const short_series d;
  const auto s = regime_k_test::regime_k_spec(3, {d.series, d.t, d.x, d.y});
  const le::row_model m = le::build_row_model(s, 5);
  // a chain that moves, and one that leaves its state with probability about 1e-6
  for (const bool still : {false, true}) {
    std::vector<double> x = {0.1, 0.2, 1.0, 0.1, 2.0, -0.1, 1.5, 2.0, 0.2, 0.8, 2.2, 0.4, 0.1, -0.2};
    if (still)
      for (int e = 6; e < 12; ++e) x[e] = 13.5 + 0.1 * e;
    REQUIRE(static_cast<int>(x.size()) == m.n_coordinates());
    const std::vector<double> gamma = matrix_of({x.begin() + 6, x.begin() + 12});
    const auto v = le::row_model_unit_law_values<regime_k_test::regime3_distribs>(m, x);
    check_states(still ? "three states, nearly still" : "three states", s, v,
                 std::vector<std::vector<double>>(d.y.size(), gamma), 1e-14,
                 // the step forms the filtered probability of the last state, here about 1e-6, by a difference
                 still ? 1e-11 : 1e-14);
  }
}

TEST_CASE("engine unit states: three states whose transitions change with the unit") {
  const short_series d;
  auto s = regime_k_test::regime_k_spec(3, {d.series, d.t, d.x, d.y});
  // coordinate 12 is the slope of x on gamma_01 and gamma_12, and the effect of the series enters gamma_21 too
  s.n_global = 13;
  const std::vector<double> one(d.y.size(), 1.0);
  s.design.resize(6);
  for (int k = 0; k < 3; ++k) s.design.push_back(le::design_group_effect(s, k, one, 0));
  auto& r = s.reduction.recursion;
  r.n_coefficient_covariates = 1;
  r.coefficient_covariates = d.x;
  r.coefficient_terms = {{0, 0, 12}, {3, 0, 12}, {5, -1, 13}};
  const std::vector<double> x = {0.1, 0.2, 1.0, 0.1, 2.0, -0.1, 1.5, 2.0, 0.2, 0.8, 2.2, 0.4, 1.3, 0.6, -0.7};
  std::vector<std::vector<double>> gamma;
  for (std::size_t i = 0; i < d.y.size(); ++i) {
    std::vector<double> g(x.begin() + 6, x.begin() + 12);
    g[0] += x[12] * d.x[i], g[3] += x[12] * d.x[i], g[5] += x[13 + d.series[i]];
    gamma.push_back(matrix_of(g));
  }
  // the two routes of the coordinates: by series, and crossed
  for (const bool crossed : {false, true}) {
    r.force_union = crossed;
    const le::row_model m = le::build_row_model(s, 5);
    REQUIRE(m.rec.crossed == crossed);
    REQUIRE(static_cast<int>(x.size()) == m.n_coordinates());
    const auto v = le::row_model_unit_law_values<regime_k_test::regime3_distribs>(m, x);
    check_states(crossed ? "three states, moving chain, crossed" : "three states, moving chain", s, v, gamma, 1e-14,
                 1e-14);
  }
}
