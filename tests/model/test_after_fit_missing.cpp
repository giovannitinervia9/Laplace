// What a fit answers when some components of a vector response are missing: a free covariance, entered by this unit.
#include "fit_common.hpp"
#include "save_common.hpp"

#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/model/register_law.hpp>

#include <cmath>
#include <cstddef>
#include <limits>
#include <string>

using namespace fit_test;

#ifdef LAPLACE_TEST_ENTER_MVGAUSSIAN
namespace {
using free_covariance = laplace::pdmat::unstructured_pdmat<laplace::bijector::log_cholesky_bijector>;
[[maybe_unused]] const bool entered =
    lm::enter_law_form<laplace::distrib::mvgaussian1_distrib<free_covariance>, laplace::engine::distrib_list>("mvgaussian");
}  // namespace
#endif

TEST_CASE("kinds of response: a vector with missing components") {
  constexpr std::size_t n = 60;
  constexpr double bound = 1e-12;
  et::rng r(109);
  numbers x, y1, y2;
  for (std::size_t i = 0; i < n; ++i) {
    const double z = r.norm();
    x.push_back(static_cast<double>(i % 12) / 12.0);
    y1.push_back(1.0 + 0.6 * x.back() + 0.8 * z);
    y2.push_back(i % 5 == 0 ? std::numeric_limits<double>::quiet_NaN() : -0.5 - 0.4 * x.back() + 0.66 * z + 0.88 * r.norm());
  }
  lm::data_table t;
  t.add_column("x", x);
  t.add_column("y1", y1);
  t.add_column("y2", y2);
  lm::model_description m;
  m.response(lm::column_response({"y1", "y2"}), lm::mvgaussian_distrib(lm::unstructured_structure()));
  m.parameter("y1.mu") = lm::intercept_term() + lm::linear_term("x");
  m.parameter("y2.mu") = lm::intercept_term() + lm::linear_term("x");
  const lm::fitted_model f = lm::fit(m, t, {.missing = lm::missing_rule::keep_observed});
  CHECK(f.certificate().state == lm::certificate_state::converged);

  const lm::result_table q =
      f.fitted_value_table({lm::predicted_parameters(), lm::predicted_mean(), lm::predicted_variance()});
  const lm::result_table response = f.residual_table(lm::residual_kind::response);
  const lm::result_table pearson = f.residual_table(lm::residual_kind::pearson);
  for (std::size_t i = 0; i < n; ++i)
    for (const auto& [name, seen] : {std::pair{std::string("y1"), &y1}, std::pair{std::string("y2"), &y2}}) {
      const double mu = q.numbers(name + ".mu")[i], v = q.numbers("variance(" + name + ")")[i];
      check_close("mean", q.numbers("mean(" + name + ")")[i], mu, bound);
      CHECK(v > 0.0);
      const double e = response.numbers("residual(" + name + ")")[i], p = pearson.numbers("residual(" + name + ")")[i];
      if (std::isnan((*seen)[i])) {
        CHECK((std::isnan(e) && std::isnan(p)));
        continue;
      }
      check_close("response residual", e, (*seen)[i] - mu, bound);
      check_close("Pearson residual", p, e / std::sqrt(v), bound);
    }
  const lm::result_table quantile = f.residual_table();  // the margins are Gaussian, so a component has its Pearson residual
  for (const char* name : {"residual(y1)", "residual(y2)"})
    for (std::size_t i = 0; i < n; ++i) {
      const double p = pearson.numbers(name)[i];
      if (std::isnan(p)) CHECK(std::isnan(quantile.numbers(name)[i]));
      else check_close("quantile residual", quantile.numbers(name)[i], p, bound);
      CHECK(std::isfinite(quantile.numbers("joint")[i]));
    }
  // the first row has a missing component, and nothing that reads new rows may depend on it
  const lm::result_table again = f.predict(t, {.quantities = {lm::predicted_mean()}});
  for (const char* name : {"mean(y1)", "mean(y2)"})
    for (std::size_t i = 0; i < n; ++i)
      check_close("predict() on the rows of the fit", again.numbers(name)[i], q.numbers(name)[i], bound);
  const lm::result_table draws = f.simulate(t, 3, 5);
  for (const auto& c : draws.columns())  // a draw has every component
    for (const double v : std::get<numbers>(c.values)) CHECK(std::isfinite(v));
  save_test::check_saved(f);

  // with this structure `drop_rows` keeps the rows with one response too
  const lm::fitted_model dropping = lm::fit(m, t, {.missing = lm::missing_rule::drop_rows});
  check_close("log-likelihood with drop_rows", dropping.conditional_log_likelihood(), f.conditional_log_likelihood(), bound);
}
