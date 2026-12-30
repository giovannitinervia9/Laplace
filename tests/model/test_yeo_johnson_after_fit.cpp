// After-fit checks for a Yeo-Johnson response: quantile residuals on negative and positive rows,
// refusals of untransformed-scale quantities and simulation, and save/load round trip.
#include "fit_common.hpp"
#include "save_common.hpp"

#include <laplace/model/simulation.hpp>

#include <cmath>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

using namespace fit_test;

namespace {

double yeo_johnson_transform(double y, double power) {
  const double L = std::log1p(std::fabs(y));
  if (y >= 0.0) return std::fabs(power) < 1e-12 ? L : std::expm1(power * L) / power;
  const double e = 2.0 - power;
  return std::fabs(e) < 1e-12 ? -L : -std::expm1(e * L) / e;
}

template <class F>
void check_refused_yeo_johnson(const std::string& what, F&& call) {
  CAPTURE(what);
  const lm::model_error e = error_of(std::forward<F>(call));
  CHECK(e.code() == code::not_applicable);
  CHECK(std::string(e.what()).find("Yeo-Johnson transform") != std::string::npos);
}

}  // namespace

TEST_CASE("after fit: a Yeo-Johnson response on a column of both signs") {
  et::rng r(11);
  constexpr int n = 60;
  numbers x, y;
  x.reserve(n);
  y.reserve(n);
  for (int i = 0; i < n; ++i) {
    x.push_back(static_cast<double>(i % 12) / 12.0);
    y.push_back(-0.6 + 1.2 * x.back() + 0.5 * r.norm());
  }
  std::size_t neg = n, pos = n;
  for (std::size_t i = 0; i < y.size(); ++i) {
    if (neg == n && y[i] < 0.0) neg = i;
    if (pos == n && y[i] > 0.0) pos = i;
  }
  REQUIRE(neg < y.size());
  REQUIRE(pos < y.size());

  lm::data_table table;
  table.add_column("y", y);
  table.add_column("x", x);

  lm::model_description m;
  m.response(lm::yeo_johnson_response("y"), lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x");

  const lm::fitted_model f = lm::fit(m, table);
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::converged);

  const double power = constant(f, "exponent");
  const lm::result_table q = f.residual_table();
  const numbers &mu = f.row_table().numbers("mu"), &sigma = f.row_table().numbers("sigma");
  const double z_neg = (yeo_johnson_transform(y[neg], power) - mu[neg]) / sigma[neg];
  const double z_pos = (yeo_johnson_transform(y[pos], power) - mu[pos]) / sigma[pos];
  check_close("Yeo-Johnson quantile residual (y < 0)", q.numbers("residual")[neg], z_neg, 1e-11);
  check_close("Yeo-Johnson quantile residual (y > 0)", q.numbers("residual")[pos], z_pos, 1e-11);

  check_refused_yeo_johnson("response residual", [&] { (void)f.residual_table(lm::residual_kind::response); });
  check_refused_yeo_johnson("pearson residual", [&] { (void)f.residual_table(lm::residual_kind::pearson); });
  check_refused_yeo_johnson("mean", [&] { (void)f.fitted_value_table({lm::predicted_mean()}); });
  check_refused_yeo_johnson("variance", [&] { (void)f.fitted_value_table({lm::predicted_variance()}); });
  check_refused_yeo_johnson("quantile", [&] { (void)f.fitted_value_table({lm::predicted_quantile(0.9)}); });
  check_refused_yeo_johnson("probability", [&] { (void)f.fitted_value_table({lm::predicted_probability_at_most(0.5)}); });
  check_refused_yeo_johnson("fit simulate", [&] { (void)f.simulate(table, 2, 1); });
  check_refused_yeo_johnson("model simulate", [&] { (void)lm::simulate(m, table, lm::start_from(f), 2, 1); });

  const lm::fitted_model loaded = lm::fitted_model_from_bytes(lm::fitted_model_to_bytes(f));
  CHECK(save_test::same_table(f.coefficient_table(), loaded.coefficient_table()));
  save_test::check_saved(f);
}
