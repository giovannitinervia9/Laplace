// fit() with a lasso whose rate is held, on both routes.
#include "fit_common.hpp"

using namespace fit_test;

namespace {

struct lasso_data {
  int n = 60, p = 6;
  numbers y, x;  // x by rows
  lm::data_table table;
  lasso_data() {
    et::rng r(23);
    for (int i = 0; i < n; ++i) {
      double mean = 1.0;
      for (int j = 0; j < p; ++j) {
        x.push_back(r.norm());
        mean += (j == 0 ? 1.5 : j == 1 ? -0.8 : 0.0) * x.back();
      }
      y.push_back(mean + 0.5 * r.norm());
    }
    table.add_column("lrate", y);
    table.add_matrix("X", x, n, p, lm::matrix_order::row_major);
  }
  numbers column(int j) const {
    numbers c;
    for (int i = 0; i < n; ++i) c.push_back(x[static_cast<std::size_t>(i * p + j)]);
    return c;
  }
};

lm::model_description lasso(double lambda) {
  lm::model_description m;
  m.response("lrate", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::penalized_term("X", lm::lasso_law({.lambda = lm::hold_value(lambda)}));
  return m;
}
std::string label(int j) { return "X[" + std::to_string(j + 1) + "]"; }

}  // namespace

TEST_CASE("fit: a lasso by penalized likelihood meets the conditions of its minimum") {
  const lasso_data d;
  const double lambda = 20.0;
  const lm::fitted_model f = lm::fit(lasso(lambda), d.table,
      {.method = lm::fit_method::penalized_likelihood, .inner_tolerance = 1e-12});
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::converged);
  CHECK(!f.certificate().criterion_search);
  const double sigma = constant(f, "sigma");
  numbers residual = d.y;
  for (int i = 0; i < d.n; ++i) {
    residual[static_cast<std::size_t>(i)] -= coefficient(f, "mu", "intercept");
    for (int j = 0; j < d.p; ++j)
      residual[static_cast<std::size_t>(i)] -= d.x[static_cast<std::size_t>(i * d.p + j)] * coefficient(f, "mu", label(j));
  }
  int zeros = 0;
  const auto& t = f.coefficient_table();
  for (int j = 0; j < d.p; ++j) {
    const numbers c = d.column(j);
    double score = 0.0;
    for (std::size_t i = 0; i < c.size(); ++i) score += c[i] * residual[i] / (sigma * sigma);
    const std::size_t row = row_of(t, {{"label", label(j)}});
    const double b = t.numbers("estimate")[row];
    if (b == 0.0) {
      ++zeros;
      CHECK(std::fabs(score) <= lambda);
      CHECK(t.text("state")[row] == "at_kink");
      CHECK(std::isnan(t.numbers("standard_error")[row]));
    } else {
      check_close("score of a coefficient off its kink", score, std::copysign(lambda, b), 1e-5);
      CHECK(t.text("state")[row] == "estimated");
      CHECK(t.numbers("standard_error")[row] > 0.0);
    }
  }
  CHECK(zeros >= 1);
  CHECK(zeros <= 4);
  CHECK(static_cast<int>(f.certificate().coefficients_at_kink.size()) == zeros);
}

TEST_CASE("fit: a lasso by the marginal criterion gives the numbers of the engine run by hand") {
  const lasso_data d;
  const lm::fitted_model f = lm::fit(lasso(5.0), d.table);
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::converged);
  CHECK(f.criterion().options.kink_integral == lm::kink_integral_kind::expectation_propagation);
  CHECK(f.criterion().options.kink_correction == lm::kink_correction_kind::none);
  CHECK(std::ranges::any_of(f.certificate().events, [](const auto& e) {
    return e.kind == lm::certificate_event_kind::inexact_integral && e.name == "expectation_propagation" && e.count > 0;
  }));

  const numbers one(static_cast<std::size_t>(d.n), 1.0);
  le::row_model_spec s;
  s.n_predictors = 2;
  s.y = d.y;
  s.n_global = d.p + 2;
  s.design = {le::design_column(0, one, 0)};
  for (int j = 0; j < d.p; ++j) s.design.push_back(le::design_column(0, d.column(j), 1 + j));
  s.design.push_back(le::design_column(1, one, d.p + 1));
  s.nodes = {et::link_node(1)};
  s.param_value = {0, 2};
  // exp(-lambda |b|) lambda / 2 is the Laplace density of scale 1 / lambda
  hand_fit h(s, "gaussian1", {et::univariate_prior(laplace::distrib::laplace1_distrib{}, 1, d.p, 1, {-1}, {0.2})}, {},
             {d.p + 1});
  check_close("criterion", f.criterion().value, h.report.optimizer.value, 1e-10);
  check_close("sigma", constant(f, "sigma"), std::exp(h.u(0)), 1e-8);
  for (int j = 0; j < d.p; ++j)
    check_close("coefficient", coefficient(f, "mu", label(j)), h.x(static_cast<std::size_t>(1 + j)), 1e-7);
}

TEST_CASE("fit: the rate of a lasso cannot be estimated by the criterion") {
  const lasso_data d;
  lm::model_description m;
  m.response("lrate", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::penalized_term("X", lm::lasso_law());
  CHECK_THROWS_AS(lm::fit(m, d.table), lm::model_error);
}
