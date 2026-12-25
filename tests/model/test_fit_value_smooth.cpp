// fit() on a model whose dispersion is a smooth of the mean's predictor, against the engine run by hand.
#include "../../src/model/fitted_model_data.hpp"
#include "fit_common.hpp"

#include <laplace/model/plain_lowering.hpp>
#include <laplace/model/validate.hpp>

using namespace fit_test;

TEST_CASE("fit: a smooth of a value has its penalty, and its smoothing parameter is estimated") {
  et::rng r(23);
  const int n = 200;
  numbers y, dose;
  for (int i = 0; i < n; ++i) {
    dose.push_back(r.unif());
    const double eta = 1.0 + 2.0 * dose.back();
    y.push_back(eta + std::exp(-1.0 + std::sin(2.5 * eta)) * r.norm());
  }
  lm::data_table t;
  t.add_column("y", y);
  t.add_column("dose", dose);
  lm::model_description m;
  const auto eta = m.value("eta", lm::intercept_term() + lm::linear_term("dose"));
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = eta;
  m.parameter("sigma") = lm::smooth_of_term(eta, {.dimension = 7, .range = lm::value_range{0.0, 4.0}});

  const auto low = lm::lower_plain_model(m, t, lm::validate(m, t, lm::missing_rule::refuse));
  REQUIRE(low.smooths.size() == 1);
  REQUIRE(low.held.empty());
  const lm::lowered_smooth& s = low.smooths[0];
  hand_fit h(low.spec, "gaussian1", {et::smooth_prior(s.first, s.columns, s.penalty.at(0), 0, 0.0)}, {0.0}, {},
             laplace::bijector::scalar_bijector{});  // the engine keeps the logarithm of a weight
  const lm::fitted_model f = lm::fit(m, t, {.starts = {{"sigma", s.term, "lambda", 1.0}}});
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::converged);
  REQUIRE(f.hyper_table().row_count() == 1);
  check_close("criterion", f.criterion().value, h.report.optimizer.value, 1e-12);
  check_close("log lambda", f.hyper_table().numbers("free_estimate")[0], h.u(0), 1e-9);
  REQUIRE(f.coefficient_table().row_count() == low.coordinates.size());
  for (std::size_t j = 0; j < low.coordinates.size(); ++j)
    check_close("coefficient", f.coefficient_table().numbers("estimate")[j], h.x(j), 1e-9);
  CHECK(f.data().smooth_products.at(0).empty());

  // the fit keeps what new rows need, the basis of the smooth included
  const auto again = lm::lower_new_rows(m, f.data().lowered, t, lm::validate(m, t, lm::missing_rule::refuse));
  CHECK(again.value_bases.size() == 1);
  CHECK(again.coordinates == low.coordinates);
}
