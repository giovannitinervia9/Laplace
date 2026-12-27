// fit() on a lasso beside a smooth of a moving value: a step of the outer search cannot send the weight of the smooth to
// values where the criterion has no digits left.
#include "fit_common.hpp"

#include <cmath>

using namespace fit_test;

#ifdef LAPLACE_TEST_HAS_FORMULA
TEST_CASE("fit: a lasso beside a smooth of a moving value ends at its optimum") {
  et::rng r(4);
  const int n = 2000;
  numbers y, time;
  std::vector<numbers> z(5);
  for (int i = 0; i < n; ++i) {
    time.push_back(10.0 * r.unif());
    const double mean = 1.0 + 0.3 * time.back();
    for (auto& c : z) c.push_back(r.norm());
    y.push_back(mean + std::exp(0.4 * z[0].back()) * std::exp(-1.5 + std::sin(2.0 * mean)) * r.norm());
  }
  numbers x;
  for (const auto& c : z) x.insert(x.end(), c.begin(), c.end());
  lm::data_table t;
  t.add_column("y", y);
  t.add_column("time", time);
  t.add_matrix("X", x, n, 5, lm::matrix_order::column_major);

  lm::model_description m;
  const auto eta = m.value("eta", lm::intercept_term() + lm::linear_term("time"));
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = eta;
  m.parameter("sigma") = lm::intercept_term() + lm::penalized_term("X", lm::lasso_law({.lambda = lm::hold_value(20.0)})) +
                         lm::smooth_of_term(eta, {.dimension = 6, .range = lm::value_range{0.0, 5.0}});
  const lm::fitted_model f = lm::fit(m, t);
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::converged);
  CHECK(std::abs(f.criterion().value - -148.57535052755) <= 2e-6);
}
#endif
