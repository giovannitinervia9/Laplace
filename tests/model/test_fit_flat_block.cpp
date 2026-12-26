// fit() with a flat block of coefficients shared by two equations.
#include "fit_common.hpp"

#include <cmath>

using namespace fit_test;

namespace {

struct flat_data {
  int n = 60;
  numbers x, z, y;
  lm::data_table table;
  flat_data() {
    for (int i = 0; i < n; ++i) {
      const double xi = std::sin(1.7 * i);
      const double zi = std::cos(0.9 * i);
      const double ei = std::sin(12.9898 * i);
      x.push_back(xi);
      z.push_back(zi);
      y.push_back(0.5 + xi + std::exp(-1.0 + 0.6 * zi) * 1.4 * ei);
    }
    table.add_column("x", x);
    table.add_column("z", z);
    table.add_column("y", y);
  }
};

lm::model_description flat_model(std::optional<double> hold_beta = std::nullopt) {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  auto beta = m.coefficients("beta", {.size = 1});
  beta.law(lm::flat_law());
  if (hold_beta) beta.hold("1", *hold_beta);
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x") + lm::column("x") * beta[1];
  m.parameter("sigma") = lm::intercept_term() + lm::column("z") * beta[1];
  return m;
}

struct score_sums {
  double s_a = 0.0, s_b = 0.0, s_c = 0.0, s_d = 0.0;
};

score_sums gaussian_scores(const flat_data& data, double a, double b, double c, double d) {
  score_sums s;
  for (int i = 0; i < data.n; ++i) {
    const auto k = static_cast<std::size_t>(i);
    const double r = data.y[k] - a - (b + d) * data.x[k];
    const double sigma = std::exp(c + d * data.z[k]);
    const double s2 = sigma * sigma;
    const double w = r * r / s2 - 1.0;
    s.s_a += r / s2;
    s.s_b += data.x[k] * r / s2;
    s.s_c += w;
    s.s_d += data.z[k] * w + data.x[k] * r / s2;
  }
  return s;
}

}  // namespace

TEST_CASE("fit: a flat block in two equations is at the maximum of the likelihood") {
  const flat_data data;
  const lm::fitted_model f = lm::fit(flat_model(), data.table,
                                     {.method = lm::fit_method::penalized_likelihood, .inner_tolerance = 1e-12});
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::converged);

  const auto& t = f.coefficient_table();
  REQUIRE(t.row_count() == 4);
  const std::size_t row_beta = row_of(t, {{"equation", ""}, {"term", "beta"}, {"label", "1"}});
  const double a = coefficient(f, "mu", "intercept");
  const double b = coefficient(f, "mu", "x");
  const double c = coefficient(f, "sigma", "intercept");
  const double d = t.numbers("estimate")[row_beta];

  const score_sums s = gaussian_scores(data, a, b, c, d);
  CHECK(std::fabs(s.s_a) < 1e-6);
  CHECK(std::fabs(s.s_b) < 1e-6);
  CHECK(std::fabs(s.s_c) < 1e-6);
  CHECK(std::fabs(s.s_d) < 1e-6);

  const double se = t.numbers("standard_error")[row_beta];
  CHECK(std::isfinite(se));
  CHECK(se > 0.0);
}

TEST_CASE("fit: a start and a held value of a flat block") {
  const flat_data data;
  const lm::fit_options base_options{.method = lm::fit_method::penalized_likelihood, .inner_tolerance = 1e-12};
  const lm::fitted_model f1 = lm::fit(flat_model(), data.table, base_options);
  REQUIRE(f1.certificate().state == lm::certificate_state::converged);

  lm::fit_options with_start = base_options;
  with_start.starts = {{"", "beta", "1", 0.3}};
  const lm::fitted_model f2 = lm::fit(flat_model(), data.table, with_start);
  CAPTURE(f2.certificate().reason);
  CHECK(f2.certificate().state == lm::certificate_state::converged);
  CHECK(std::fabs(coefficient(f2, "mu", "intercept") - coefficient(f1, "mu", "intercept")) < 1e-6);
  CHECK(std::fabs(coefficient(f2, "mu", "x") - coefficient(f1, "mu", "x")) < 1e-6);
  CHECK(std::fabs(coefficient(f2, "sigma", "intercept") - coefficient(f1, "sigma", "intercept")) < 1e-6);
  CHECK(std::fabs(coefficient(f2, "", "1") - coefficient(f1, "", "1")) < 1e-6);

  const lm::fitted_model f3 = lm::fit(flat_model(0.25), data.table, base_options);
  CAPTURE(f3.certificate().reason);
  CHECK(f3.certificate().state == lm::certificate_state::converged);
  const auto& t = f3.coefficient_table();
  const std::size_t row_beta = row_of(t, {{"equation", ""}, {"term", "beta"}, {"label", "1"}});
  CHECK(t.numbers("estimate")[row_beta] == doctest::Approx(0.25));
  CHECK(t.text("state")[row_beta] == "held");

  const score_sums s = gaussian_scores(data, coefficient(f3, "mu", "intercept"), coefficient(f3, "mu", "x"),
                                       coefficient(f3, "sigma", "intercept"), 0.25);
  CHECK(std::fabs(s.s_a) < 1e-6);
  CHECK(std::fabs(s.s_b) < 1e-6);
  CHECK(std::fabs(s.s_c) < 1e-6);
}

TEST_CASE("fit: a flat block by the marginal criterion") {
  const flat_data data;
  const lm::fitted_model f = lm::fit(flat_model(), data.table);
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::converged);
  const auto& t = f.coefficient_table();
  const std::size_t row_beta = row_of(t, {{"equation", ""}, {"term", "beta"}, {"label", "1"}});
  CHECK(t.text("role")[row_beta] == "integrated");
}
