// The predicted, filtered and smoothed probabilities of a hidden Markov chain of two states.
#include "regime_common.hpp"
#include "unit_states_common.hpp"

namespace {
using namespace unit_states_test;
using regime_test::regime_distribs;

double stay(double g) { return 1.0 / (1.0 + std::exp(-g)); }
}  // namespace

TEST_CASE("engine unit states: two states") {
  const short_series d;
  auto s = regime_test::regime_spec(d.series, d.t, d.x, d.y);
  // the chain is symmetric and constant, then its two coordinates are mu_0 and mu_1, which change with the unit
  for (const bool moving : {false, true}) {
    if (moving) s.reduction.recursion.step_value = {4, 5};
    const le::row_model m = le::build_row_model(s, 3);
    const std::vector<double> x = {0.1, 0.25, 1.4, 0.35, 0.8, 0.1, -0.2};
    REQUIRE(static_cast<int>(x.size()) == m.n_coordinates());
    const auto v = le::row_model_unit_law_values<regime_distribs>(m, x);
    std::vector<std::vector<double>> gamma;
    for (int i = 0; i < v.n_units; ++i) {
      const double a = stay(moving ? v.parameters[3 * i] : x[4]), b = stay(moving ? v.parameters[3 * i + 1] : x[4]);
      gamma.push_back({a, 1.0 - a, 1.0 - b, b});
    }
    check_states(moving ? "two states, moving chain" : "two states", s, v, gamma, 1e-14, 1e-14);
  }
}

TEST_CASE("engine unit states: a series with a response that no state can give") {
  short_series d;
  int bad = -1;
  for (std::size_t i = 0; i < d.x.size(); ++i)
    if (d.series[i] == 0) {
      if (d.t[i] == 3.0) bad = static_cast<int>(i);
    }
  REQUIRE(bad >= 0);
  d.y[bad] = 2.5;  // outside the support of the law of both states
  const auto s = regime_test::regime_spec(d.series, d.t, d.x, d.y);
  const le::row_model m = le::build_row_model(s, 3);
  const auto v = le::row_model_unit_law_values<regime_distribs>(m, {0.1, 0.25, 1.4, 0.35, 0.8, 0.1, -0.2});
  CHECK(v.log_density[bad] == -ld::distrib_infinity);
  for (int i = 0; i < v.n_units; ++i)
    for (int k = 0; k < 2; ++k) {
      CHECK(std::isnan(v.state_probability[2 * i + k]) == (d.series[i] == 0));
      if (i == bad) CHECK(std::isnan(v.component_probability[2 * i + k]));
      if (d.series[i] == 1 || d.t[i] < 3.0) CHECK(std::isfinite(v.component_probability[2 * i + k]));
    }
}
