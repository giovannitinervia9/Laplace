// The outer passes of orders 3 and 4 of hidden Markov chains with coefficient terms: three states against central
// differences of the order-2 objects, two states against regime2 with a predictor on its transitions.
#include "recursion_coef_regime_models.hpp"

using namespace recursion_coef_test;
using namespace regime_k_test;

TEST_CASE("engine: a chain of three states with coefficient terms, outer passes against differences") {
  const model_reference ref = read_model(reference_file, "regime");
  for (const bool crossed : {false, true}) {
    const le::row_model m = le::build_row_model(regime3_coef_spec(crossed), poisson_mixture3::n_params, 16);
    outer4_test::check_order4_differences<regime3_distribs>(crossed ? "regime crossed" : "regime nested", "0", m, ref.x0);
  }
}

TEST_CASE("engine: two states with coefficient terms equal regime2 with a predictor, outer passes") {
  const auto [v, g] = regime2_twin_specs();
  const int P = regime_test::poisson_mixture::n_params;
  const le::row_model mv = le::build_row_model(v, P, 16), mg = le::build_row_model(g, P, 16);
  std::vector<double> x = {0.1, 0.25, 1.4, 0.35, 1.5, 0.3};
  while (static_cast<int>(x.size()) < mg.n_coordinates()) x.push_back(0.2 * std::sin(1.3 * x.size()));
  std::vector<double> w1, w2, v1, v2;
  outer4_test::make_w_vectors(mg.n_coordinates(), w1, w2);
  outer4_test::make_v_vectors(mg.n_coordinates(), v1, v2);
  const auto W = outer4_test::dense_outer_w(w1, w2);
  const double worst = worst_relative(
      outer4_test::run_outer_order4<regime_test::regime_distribs>(mv, x, W, {v1, v2}),
      outer4_test::run_outer_order4<regime_test::regime_distribs>(mg, x, W, {v1, v2}));
  MESSAGE("regime K = 2 with coefficient terms against regime2, outer: ", worst);
  CHECK(worst <= 1e-14);  // measured on gcc: 3.9e-16
}
