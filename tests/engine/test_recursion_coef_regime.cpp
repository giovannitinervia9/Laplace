// Hidden Markov chains with explanatory variables and random effects on their transitions: three states against
// mpmath (nested, crossed), a zero covariate against the chain without terms, and two states on the vector route
// against regime2, whose transition coordinates are linear predictors.
#include "recursion_coef_regime_models.hpp"

using namespace recursion_coef_test;
using namespace regime_k_test;

constexpr double coef_reference_bound = 2e-14;  // measured on gcc: 5.7e-15
constexpr double coef_twin_bound = 5e-15;       // measured on gcc: 7.2e-16

TEST_CASE("engine: a chain of three states with coefficient terms against mpmath") {
  for (const bool crossed : {false, true}) {
    const le::row_model m = le::build_row_model(regime3_coef_spec(crossed), poisson_mixture3::n_params, 16);
    REQUIRE(m.rec.crossed == crossed);
    check_inner<regime3_distribs>(crossed ? "regime crossed" : "regime nested", m, read_model(reference_file, "regime"),
                                  coef_reference_bound);
  }
}

TEST_CASE("engine: a chain of three states with a zero coefficient covariate equals the chain without terms") {
  const le::row_model_spec s = regime_k_spec(3, read_data("engine_regime_k3_inner_data.csv"));
  const std::vector<double> x = {0.1, 0.25, 1.1, 0.35, 1.9, -0.1, 1.8, 2.4, 1.7, 2.1, 2.0, 1.5, 0.1, -0.2, 0.05};
  check_zero_covariate<regime3_distribs>("regime K = 3", s, poisson_mixture3::n_params, x, false);
}

TEST_CASE("engine: two states with coefficient terms equal regime2 with a predictor on its transitions") {
  auto [v, g] = regime2_twin_specs();
  const int P = regime_test::poisson_mixture::n_params;
  const le::row_model mg = le::build_row_model(g, P, 16);
  std::vector<double> x = {0.1, 0.25, 1.4, 0.35, 1.5, 0.3};
  while (static_cast<int>(x.size()) < mg.n_coordinates()) x.push_back(0.2 * std::sin(1.3 * x.size()));
  for (const bool crossed : {false, true}) {
    v.reduction.recursion.force_union = crossed;
    const le::row_model mv = le::build_row_model(v, P, 16);
    REQUIRE(mv.rec.crossed == crossed);
    const double worst = worst_difference<regime_test::regime_distribs, regime_test::regime_distribs>(mv, mg, x, false);
    MESSAGE("regime K = 2 with coefficient terms against regime2, ", std::string(crossed ? "crossed" : "nested"), ": ", worst);
    CHECK(worst <= coef_twin_bound);
  }
}
