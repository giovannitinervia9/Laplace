// Round-trip saving of fits with two Poisson components, two latent classes and two hidden states.
#include "fit_common.hpp"
#include "save_common.hpp"

#include <cmath>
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

lm::model_description two_means(const lm::distrib_description& law) {
  lm::model_description m;
  m.response("count", law);
  m.parameter("mu").per_component() = lm::intercept_term();
  return m;
}

lm::start_value component_start(const std::string& equation, double value) {
  return {equation, "intercept", "intercept", value};
}

}  // namespace

TEST_CASE("save: mixture of two Poisson components") {
  engine_test::rng r(51);
  constexpr int n = 150;
  std::vector<double> y;
  y.reserve(n);
  for (int i = 0; i < n; ++i) y.push_back(draw_poisson(r, r.unif() < 0.4 ? 1.5 : 8.0));
  lm::data_table data;
  data.add_column("count", std::move(y));

  const lm::model_description m = two_means(lm::named_distrib("poisson").mixture(2));
  const lm::fitted_model fit = lm::fit(
      m, data,
      {.method = lm::fit_method::marginal_laplace, .starts = {component_start("mu[1]", 0.0), component_start("mu[2]", 2.0)}});
  CAPTURE(fit.certificate().reason);
  CHECK(fit.certificate().state == lm::certificate_state::converged);
  check_saved(fit, &data);
}

TEST_CASE("save: two Poisson latent classes") {
  engine_test::rng r(52);
  constexpr int groups = 25;
  constexpr int per_group = 6;
  std::vector<double> y;
  std::vector<int> g;
  std::vector<std::string> names;
  y.reserve(groups * per_group);
  g.reserve(groups * per_group);
  for (int k = 0; k < groups; ++k) {
    names.push_back("g" + std::to_string(k));
    const double mean = r.unif() < 0.5 ? 2.0 : 5.0;
    for (int i = 0; i < per_group; ++i) {
      y.push_back(draw_poisson(r, mean));
      g.push_back(k);
    }
  }
  lm::data_table data;
  data.add_column("count", std::move(y));
  data.add_factor("g", std::move(g), names);

  const lm::model_description m = two_means(lm::named_distrib("poisson").latent_classes(2, {.by = "g"}));
  const lm::fitted_model fit = lm::fit(
      m, data,
      {.method = lm::fit_method::marginal_laplace, .starts = {component_start("mu[1]", 0.5), component_start("mu[2]", 1.8)}});
  CAPTURE(fit.certificate().reason);
  CHECK(fit.certificate().state == lm::certificate_state::converged);

  lm::data_table new_rows;
  new_rows.add_factor("g", std::vector<int>{0, 10, 24}, names);
  check_saved(fit, &new_rows);
}

TEST_CASE("save: two Poisson hidden states") {
  engine_test::rng r(53);
  constexpr int n = 150;
  std::vector<double> y, time;
  y.reserve(n);
  time.reserve(n);
  int state = 0;
  for (int i = 0; i < n; ++i) {
    if (r.unif() < (state == 0 ? 0.1 : 0.3)) state = 1 - state;
    y.push_back(draw_poisson(r, state == 0 ? 1.0 : 7.0));
    time.push_back(static_cast<double>(i));
  }
  lm::data_table data;
  data.add_column("count", std::move(y));
  data.add_column("time", std::move(time));

  const lm::model_description m = two_means(lm::named_distrib("poisson").hidden_states(2, {.order = "time"}));
  const lm::fitted_model fit = lm::fit(
      m, data,
      {.method = lm::fit_method::marginal_laplace, .starts = {component_start("mu[1]", 0.0), component_start("mu[2]", 2.0)}});
  CAPTURE(fit.certificate().reason);
  CHECK(fit.certificate().state == lm::certificate_state::converged);
  check_saved(fit, &data);
}
