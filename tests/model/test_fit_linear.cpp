// fit() on a linear regression: against its closed form and against the engine run by hand.
#include "description_models.hpp"
#include "fit_common.hpp"

using namespace fit_test;

namespace {

// least squares on the columns 1, x1, x2
struct least_squares {
  double beta[3] = {}, inverse[3][3] = {}, rss = 0.0;
  explicit least_squares(const linear_data& d) {
    double a[3][6] = {}, b[3] = {};
    const std::size_t n = d.y.size();
    const auto row = [&](std::size_t i, int j) { return j == 0 ? 1.0 : j == 1 ? d.x1[i] : d.x2[i]; };
    for (std::size_t i = 0; i < n; ++i)
      for (int j = 0; j < 3; ++j) {
        b[j] += row(i, j) * d.y[i];
        for (int k = 0; k < 3; ++k) a[j][k] += row(i, j) * row(i, k);
      }
    for (int j = 0; j < 3; ++j) a[j][3 + j] = 1.0;
    for (int p = 0; p < 3; ++p) {
      const double pivot = a[p][p];
      for (double& v : a[p]) v /= pivot;
      for (int j = 0; j < 3; ++j) {
        if (j == p) continue;
        const double f = a[j][p];
        for (int k = 0; k < 6; ++k) a[j][k] -= f * a[p][k];
      }
    }
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 3; ++k) inverse[j][k] = a[j][3 + k], beta[j] += inverse[j][k] * b[k];
    for (std::size_t i = 0; i < n; ++i) {
      double e = d.y[i];
      for (int j = 0; j < 3; ++j) e -= row(i, j) * beta[j];
      rss += e * e;
    }
  }
};

const lm::fit_options tight{.inner_tolerance = 1e-12, .outer_tolerance = 1e-12};

}  // namespace

TEST_CASE("fit: a linear regression by its marginal criterion is least squares with n - p degrees of freedom") {
  const linear_data d(40);
  const least_squares ls(d);
  const lm::fitted_model f = lm::fit(model_description_test::linear_regression(), d.table, tight);
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::converged);
  CHECK(f.certificate().route == lm::fit_route::marginal_criterion);
  const double sigma = std::sqrt(ls.rss / 37.0);
  check_close("sigma", constant(f, "sigma"), sigma, 1e-7);
  check_close("standard error of sigma", constant(f, "sigma", "standard_error"), sigma / std::sqrt(74.0), 1e-7);
  const char* label[3] = {"intercept", "x1", "x2"};
  for (int j = 0; j < 3; ++j) {
    check_close(label[j], coefficient(f, "mu", label[j]), ls.beta[j], 1e-10);
    check_close(std::string("standard error of ") + label[j], coefficient(f, "mu", label[j], "standard_error"),
                sigma * std::sqrt(ls.inverse[j][j]), 1e-7);
  }
  const double log_2pi = std::log(2.0 * std::acos(-1.0));
  double determinant = 1.0;  // of (X'X)^-1, by its first row
  const auto& v = ls.inverse;
  determinant = v[0][0] * (v[1][1] * v[2][2] - v[1][2] * v[2][1]) - v[0][1] * (v[1][0] * v[2][2] - v[1][2] * v[2][0]) +
                v[0][2] * (v[1][0] * v[2][1] - v[1][1] * v[2][0]);
  const double reml = -0.5 * 37.0 * (log_2pi + 2.0 * std::log(sigma) + 1.0) + 0.5 * std::log(determinant);
  CHECK(f.log_likelihood().kind == lm::likelihood_kind::marginal);
  check_close("marginal log-likelihood", f.log_likelihood().value, reml, 1e-10);
  CHECK(f.criterion().kind == lm::criterion_kind::laplace_marginal);
  CHECK(f.criterion().value == -f.log_likelihood().value);
  check_close("conditional log-likelihood", f.conditional_log_likelihood(),
              -0.5 * 40.0 * (log_2pi + 2.0 * std::log(sigma)) - 0.5 * 37.0, 1e-10);
}

TEST_CASE("fit: a linear regression gives the numbers of the engine run by hand") {
  const linear_data d(40);
  le::row_model_spec s;
  s.n_predictors = 2;
  s.y = d.y;
  s.n_global = 4;
  const numbers one(40, 1.0);
  s.design = {le::design_column(0, one, 0), le::design_column(0, d.x1, 1), le::design_column(0, d.x2, 2),
              le::design_column(1, one, 3)};
  s.nodes = {et::link_node(1)};
  s.param_value = {0, 2};
  hand_fit h(s, "gaussian1", {}, {}, {3});
  const lm::fitted_model f = lm::fit(model_description_test::linear_regression(), d.table);
  CHECK(f.criterion().value == h.report.optimizer.value);
  CHECK(coefficient(f, "sigma", "intercept") == h.u(0));
  CHECK(coefficient(f, "sigma", "intercept", "standard_error") == doctest::Approx(h.error_of_u(0)).epsilon(1e-14));
  const char* label[3] = {"intercept", "x1", "x2"};
  for (int j = 0; j < 3; ++j) {
    CHECK(coefficient(f, "mu", label[j]) == h.x(static_cast<std::size_t>(j)));
    CHECK(f.coefficient_table(lm::covariance_kind::conditional).numbers("standard_error")[static_cast<std::size_t>(j)] ==
          std::sqrt(h.criterion.inverse_curvature_entry(j, j, le::inner_curvature_directions::off_kinks)));
  }
  CHECK(f.certificate().criterion_search->iterations == h.report.optimizer.iterations);

  // the law of each row, from the estimates
  const lm::result_table& rows = f.row_table();
  REQUIRE(rows.row_count() == 40);
  double total = 0.0;
  for (std::size_t i = 0; i < 40; ++i) {
    const double mu = h.x(0) + h.x(1) * d.x1[i] + h.x(2) * d.x2[i], sigma = std::exp(h.u(0)), z = (d.y[i] - mu) / sigma;
    CHECK(rows.numbers("row")[i] == static_cast<double>(i + 1));
    check_close("mean of a row", rows.numbers("mu")[i], mu, 1e-14);
    CHECK(rows.numbers("sigma")[i] == doctest::Approx(sigma).epsilon(1e-14));
    check_close("log-density of a row", rows.numbers("log_density")[i],
                -0.5 * z * z - std::log(sigma) - 0.5 * std::log(2.0 * std::acos(-1.0)), 1e-13);
    total += rows.numbers("log_density")[i];
  }
  check_close("sum of the log-densities", total, f.conditional_log_likelihood(), 1e-13);
}

TEST_CASE("fit: a linear regression by penalized likelihood, and with sigma held") {
  const linear_data d(40);
  const least_squares ls(d);
  lm::fit_options o = tight;
  o.method = lm::fit_method::penalized_likelihood;
  const lm::fitted_model f = lm::fit(model_description_test::linear_regression(), d.table, o);
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::converged);
  CHECK(!f.certificate().criterion_search);
  check_close("maximum likelihood sigma", constant(f, "sigma"), std::sqrt(ls.rss / 40.0), 1e-7);
  CHECK(f.log_likelihood().kind == lm::likelihood_kind::conditional);
  CHECK(f.criterion().value == doctest::Approx(-f.log_likelihood().value).epsilon(1e-14));

  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1").hold("sigma", 2.0));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term({"x1", "x2"});
  const lm::fitted_model g = lm::fit(m, d.table);
  CHECK(g.certificate().route == lm::fit_route::penalized_likelihood);
  CHECK(g.certificate().state == lm::certificate_state::converged);
  check_close("sigma held", coefficient(g, "mu", "x1", "standard_error"), 2.0 * std::sqrt(ls.inverse[1][1]), 1e-12);
  CHECK(constant(g, "sigma") == 2.0);
  CHECK(std::isnan(constant(g, "sigma", "standard_error")));
}

TEST_CASE("fit: the example of the manual") {
  lm::data_table data;
  data.add_column("y", numbers{1.1, 1.9, 3.2, 3.8, 5.3, 5.9, 7.2, 7.8});
  data.add_column("x", numbers{1, 2, 3, 4, 5, 6, 7, 8});
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("x");
  const lm::fitted_model f = lm::fit(m, data);
  CHECK(f.certificate().state == lm::certificate_state::converged);
  const lm::result_table& t = f.coefficient_table();
  REQUIRE(t.row_count() == 3);
  if (std::getenv("LAPLACE_PRINT_ERRORS") == nullptr) return;
  std::printf("%s\n", f.certificate().reason.c_str());
  for (std::size_t i = 0; i < 3; ++i)
    std::printf("%s | %s | %.4f | %.4f\n", t.text("equation")[i].c_str(), t.text("label")[i].c_str(),
                t.numbers("estimate")[i], t.numbers("standard_error")[i]);
}
