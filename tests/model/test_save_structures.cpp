// Round-trip saving of random slopes, named curves, score-driven recursions and categorical responses.
#include "fit_common.hpp"
#include "save_common.hpp"

#include <laplace/model/compiled_forms.hpp>

#include <cmath>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

using namespace save_test;

namespace {

double draw_poisson(engine_test::rng& r, double mean) {
  double k = 0.0;
  double p = r.unif();
  for (const double limit = std::exp(-mean); p > limit; p *= r.unif()) k += 1.0;
  return k;
}

}  // namespace

TEST_CASE("save: random intercept and slope with an unstructured matrix") {
  engine_test::rng r(111);
  constexpr int groups = 20;
  constexpr int per_group = 6;
  std::vector<double> y, x;
  std::vector<int> g;
  std::vector<std::string> names;
  for (int k = 0; k < groups; ++k) {
    names.push_back("g" + std::to_string(k));
    const double z0 = r.norm();
    const double z1 = r.norm();
    const double b0 = 0.9 * z0;
    const double b1 = 0.7 * (0.5 * z0 + std::sqrt(0.75) * z1);
    for (int m = 0; m < per_group; ++m) {
      const double xi = r.norm();
      g.push_back(k);
      x.push_back(xi);
      y.push_back(1.0 + 0.4 * xi + b0 + b1 * xi + 0.4 * r.norm());
    }
  }
  lm::data_table data;
  data.add_column("y", std::move(y));
  data.add_column("x", std::move(x));
  data.add_factor("g", std::move(g), names);

  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + lm::random_term("g", {"1", "x"});

  const lm::fitted_model fit = lm::fit(m, data);
  CAPTURE(fit.certificate().reason);
  CHECK(fit.certificate().state == lm::certificate_state::converged);
  CHECK(fit.correlation_table().row_count() == 1);

  lm::data_table new_rows;
  new_rows.add_column("x", std::vector<double>{-0.5, 0.0, 1.0});
  new_rows.add_factor("g", std::vector<int>{0, 5, 19}, names);
  check_saved(fit, &new_rows);
}

#ifdef LAPLACE_TEST_HAS_FORMULA
TEST_CASE("save: Gaussian response with a named curve") {
  engine_test::rng r(61);
  constexpr int n = 120;
  std::vector<double> y, time;
  y.reserve(n);
  time.reserve(n);
  for (int i = 0; i < n; ++i) {
    const double t = 10.0 * r.unif();
    const double mean = 1.0 + 3.0 / (1.0 + std::exp(-(t - 5.0) / 0.8));
    time.push_back(t);
    y.push_back(mean + 0.2 * r.norm());
  }
  lm::data_table data;
  data.add_column("y", std::move(y));
  data.add_column("time", std::move(time));

  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::curve_term("logistic4", "time");

  const lm::fitted_model fit = lm::fit(m, data);
  CAPTURE(fit.certificate().reason);
  CHECK(fit.certificate().state == lm::certificate_state::converged);

  lm::data_table new_rows;
  new_rows.add_column("time", std::vector<double>{2.0, 5.0, 8.0});
  check_saved(fit, &new_rows);
}
#endif

TEST_CASE("save: score-driven recursion on Poisson counts") {
  lm::compiled_form_request req;
  req.capabilities.score_recursion = true;
  try {
    (void)lm::find_compiled_form(lm::named_distrib("poisson"), req);
  } catch (const lm::model_error&) {
    MESSAGE("poisson score-driven recursion is not compiled");
    return;
  }

  engine_test::rng r(61);
  constexpr int n = 120;
  std::vector<double> day, count;
  day.reserve(n);
  count.reserve(n);
  for (int i = 0; i < n; ++i) {
    day.push_back(static_cast<double>(i));
    count.push_back(draw_poisson(r, std::exp(1.0 + 0.5 * std::sin(0.1 * i))));
  }
  lm::data_table data;
  data.add_column("day", std::move(day));
  data.add_column("count", std::move(count));

  lm::model_description m;
  m.response("count", lm::named_distrib("poisson"));
  m.parameter("mu") = lm::intercept_term() + lm::score_driven_term({.order = "day"});

  const lm::fitted_model fit = lm::fit(m, data);
  CAPTURE(fit.certificate().reason);
  CHECK(fit.certificate().state == lm::certificate_state::converged);
  check_saved(fit, &data);
}

TEST_CASE("save: response with a factor of categories") {
  try {
    (void)lm::find_compiled_form(lm::multinomial_distrib());
  } catch (const lm::model_error&) {
    MESSAGE("multinomial is not compiled");
    return;
  }

  constexpr int n = 90;
  std::vector<int> mode;
  std::vector<double> x;
  mode.reserve(n);
  x.reserve(n);
  for (int i = 0; i < n; ++i) {
    int c = (i % 10 < 4) ? 0 : (i % 10 < 7) ? 1 : 2;
    if (i % 7 == 0) c = (c + 1) % 3;
    mode.push_back(c);
    x.push_back(std::sin(1.7 * i));
  }
  lm::data_table data;
  data.add_factor("mode", std::move(mode), {"car", "bus", "train"});
  data.add_column("x", std::move(x));

  lm::model_description m;
  m.response("mode", lm::multinomial_distrib());
  m.parameter("mu[car]") = lm::intercept_term() + lm::linear_term("x");
  m.parameter("mu[bus]") = lm::intercept_term() + lm::linear_term("x");

  const lm::fitted_model fit = lm::fit(m, data);
  CAPTURE(fit.certificate().reason);
  CHECK(fit.certificate().state == lm::certificate_state::converged);

  lm::data_table new_rows;
  new_rows.add_column("x", std::vector<double>{-0.5, 0.0, 0.5});
  check_saved(fit, &new_rows);
}
