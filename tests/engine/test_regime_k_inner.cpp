// The inner passes of hidden Markov chains of 3 and 4 states on the vector route (regime) against mpmath: the value,
// gradient and observed Hessian of F = -log L, with L the sum over all state paths
// (tools/reference/engine_regime_k_inner.py); the chain of 2 states on the vector route against the same reference
// as regime2 (tools/reference/engine_regime_inner.py); the refusals of the regime step.

#include "regime_k_common.hpp"

#include <laplace/engine/inner_fit.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

using namespace regime_k_test;

namespace regime_k_inner_test {

template <class List>
void check_inner(const le::row_model& m, const std::string& reference, const char* label, double fb, double gb,
                 double hb) {
  const int N = m.n_coordinates();
  const inner_reference r = read_inner_reference(reference, N);
  REQUIRE(static_cast<int>(r.x.size()) == N);
  const le::row_assembly a = run<List>(m, r.x, le::row_quantity::observed_information);
  const std::vector<double> Hm = regime_test::dense_information(m, a);
  double gs = 0.0, hs = 0.0, ge = 0.0, he = 0.0;
  for (int i = 0; i < N; ++i) gs = std::max(gs, std::abs(r.g[i]));
  for (double v : r.H) hs = std::max(hs, std::abs(v));
  for (int i = 0; i < N; ++i) ge = std::max(ge, std::abs(a.gradient[i] - r.g[i]) / gs);
  for (std::size_t k = 0; k < r.H.size(); ++k) he = std::max(he, std::abs(Hm[k] - r.H[k]) / hs);
  const double fe = std::abs(a.value - r.F) / std::abs(r.F);
  MESSAGE("MEASURE " << std::string(label) << ": F " << a.value << " error " << fe << "; gradient " << ge << " of " << gs
                     << "; Hessian " << he << " of " << hs);
  CHECK(fe <= fb);
  CHECK(ge <= gb);
  CHECK(he <= hb);
}

}  // namespace regime_k_inner_test

TEST_CASE("engine regime: 3 states, value, gradient and observed Hessian against the sum over paths") {
  const le::row_model m =
      le::build_row_model(regime_k_spec(3, read_data("engine_regime_k3_inner_data.csv")), poisson_mixture3::n_params);
  regime_k_inner_test::check_inner<regime3_distribs>(m, "engine_regime_k3_inner.csv", "regime K = 3 inner", 1e-15,  // measured on gcc: F 0, g 2.0e-16, H 8.0e-16
                                                     2e-15, 2e-15);
}

TEST_CASE("engine regime: 4 states, value, gradient and observed Hessian against the sum over paths") {
  const le::row_model m =
      le::build_row_model(regime_k_spec(4, read_data("engine_regime_k4_inner_data.csv")), poisson_mixture4::n_params);
  regime_k_inner_test::check_inner<regime4_distribs>(m, "engine_regime_k4_inner.csv", "regime K = 4 inner", 1e-15,  // measured on gcc: F 2.1e-16, g 3.8e-16, H 6.3e-16
                                                     2e-15, 2e-15);
}

TEST_CASE("engine regime: 2 states on the vector route against the sum over paths (the regime2 reference)") {
  const le::row_model m = le::build_row_model(regime2_vector_spec(), regime_test::poisson_mixture::n_params);
  regime_k_inner_test::check_inner<regime_test::regime_distribs>(m, "engine_regime_inner.csv", "regime K = 2 vector",  // measured on gcc: F 0, g 1.2e-16, H 1.9e-16
                                                                
                                                                 1e-15, 2e-15, 2e-15);
}

TEST_CASE("engine regime: refusals") {
  const regime_data d = read_data("engine_regime_k3_inner_data.csv");
  le::row_model_spec s = regime_k_spec(3, d);
  auto refused = [&](const le::row_model_spec& t) {
    CHECK_THROWS_AS(le::build_row_model(t, poisson_mixture3::n_params), std::invalid_argument);
  };
  SUBCASE("four state predictors") {
    s.reduction.recursion.filtered_predictors = {3, 4, 0, 1};
    refused(s);
  }
  SUBCASE("a score power") {
    s.reduction.recursion.score_power = 0.5;
    refused(s);
  }
  SUBCASE("a state predictor other than the first filtered one") {
    s.reduction.recursion.state_predictor = 4;
    refused(s);
  }
  SUBCASE("a design on a state predictor") {
    s.design.push_back(le::design_column(4, std::vector<double>(s.y.size(), 1.0), 6));
    refused(s);
  }
  SUBCASE("a transition value instead of slots") {
    s.reduction.recursion.step_value = {5, 5};
    refused(s);
  }
  SUBCASE("too few transition slots") {
    s.reduction.recursion.step_slot.pop_back();
    refused(s);
  }
  SUBCASE("a level") {
    s.reduction.recursion.level_slot = 6;
    refused(s);
  }
  SUBCASE("a state predictor feeding a component's mean") {
    s.param_value = {3, 6, 7, 5, 4};
    const le::row_model m = le::build_row_model(s, poisson_mixture3::n_params);
    CHECK_THROWS_AS(run<regime3_distribs>(m, std::vector<double>(m.n_coordinates(), 0.1), le::row_quantity::value),
                    std::invalid_argument);
  }
  SUBCASE("the expected information") {
    const le::row_model m = le::build_row_model(s, poisson_mixture3::n_params);
    CHECK_THROWS_AS(run<regime3_distribs>(m, std::vector<double>(m.n_coordinates(), 0.1),
                                          le::row_quantity::expected_information),
                    std::invalid_argument);
  }
  SUBCASE("a start without x0") {
    const le::row_model m = le::build_row_model(s, poisson_mixture3::n_params);
    CHECK_THROWS_AS(le::row_model_start_values<regime3_distribs>(m), std::invalid_argument);
  }
}
