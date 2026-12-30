// The degrees of freedom and the information criteria of a fit, against closed forms.
#include "description_models.hpp"
#include "fit_common.hpp"

using namespace fit_test;

namespace {

const lm::fit_options tight{.inner_tolerance = 1e-12, .outer_tolerance = 1e-12};

double degrees(const lm::fitted_model& f, const std::string& equation, const std::string& term,
               const std::string& column = "degrees_of_freedom") {
  const lm::result_table t = f.degrees_of_freedom_table();
  return t.numbers(column)[row_of(t, {{"equation", equation}, {"term", term}})];
}
double criterion(const lm::fitted_model& f, const std::string& name, const std::string& column = "value") {
  const lm::result_table t = f.information_criterion_table();
  return t.numbers(column)[row_of(t, {{"criterion", name}})];
}

}  // namespace

TEST_CASE("inference: a linear regression has one degree of freedom for each coefficient and one for sigma") {
  const linear_data d(40);
  const lm::fitted_model f = lm::fit(model_description_test::linear_regression(), d.table, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  const lm::result_table t = f.degrees_of_freedom_table();
  CHECK(t.text("term").back() == "total");
  CHECK(t.numbers("coefficients").back() == 4.0);
  CHECK(f.degrees_of_freedom_by_column().row_count() == 0);
  // sigma counts I W, with information 2 (n - p) and variance 1 / (2 (n - p)): the uncertainty of sigma adds nothing else
  check_close("degrees of freedom", degrees(f, "", "total"), 4.0, 1e-6);
  check_close("corrected degrees of freedom", degrees(f, "", "total", "corrected_degrees_of_freedom"), 4.0, 1e-6);
  const double l = f.conditional_log_likelihood();
  check_close("conditional AIC", criterion(f, "conditional_aic"), 8.0 - 2.0 * l, 1e-6);
  CHECK(criterion(f, "conditional_aic", "log_likelihood") == l);
  CHECK(criterion(f, "marginal_aic", "degrees_of_freedom") == 4.0);  // sigma and three coefficients without a law
  check_close("marginal AIC", criterion(f, "marginal_aic"), 2.0 * f.criterion().value + 8.0, 1e-14);
  check_close("conditional BIC", criterion(f, "conditional_bic"), 4.0 * std::log(40.0) - 2.0 * l, 1e-6);
  check_close("marginal BIC", criterion(f, "marginal_bic"), 2.0 * f.criterion().value + 4.0 * std::log(40.0), 1e-14);
  const lm::result_table of_ten = f.information_criterion_table(10.0);
  check_close("marginal BIC, 10 observations", of_ten.numbers("value")[row_of(of_ten, {{"criterion", "marginal_bic"}})],
              2.0 * f.criterion().value + 4.0 * std::log(10.0), 1e-14);
  CHECK_THROWS_AS((void)f.information_criterion_table(0.0), lm::model_error);
}

TEST_CASE("inference: maximum likelihood counts its parameters") {
  const linear_data d(40);
  lm::fit_options o = tight;
  o.method = lm::fit_method::penalized_likelihood;
  const lm::fitted_model f = lm::fit(model_description_test::linear_regression(), d.table, o);
  check_close("degrees of freedom", degrees(f, "", "total"), 4.0, 1e-12);
  CHECK(degrees(f, "", "total", "corrected_degrees_of_freedom") == degrees(f, "", "total"));
  check_close("AIC", criterion(f, "conditional_aic"), 8.0 - 2.0 * f.log_likelihood().value, 1e-12);
  CHECK(f.information_criterion_table().row_count() == 3);  // no marginal criterion

  lm::data_table twice = d.table;  // each row stands for two
  twice.add_column("w", numbers(40, 2.0));
  lm::model_description weighted = model_description_test::linear_regression();
  weighted.weights("w");
  const lm::fitted_model g = lm::fit(weighted, twice, o);
  check_close("BIC with weights", criterion(g, "conditional_bic"),
              4.0 * std::log(80.0) - 2.0 * g.conditional_log_likelihood(), 1e-12);
}

TEST_CASE("inference: the effects of a balanced grouping count by their shrinkage") {
  const int groups = 6, size = 5;
  numbers y;
  std::vector<int> group;
  for (int i = 0; i < groups * size; ++i) {
    group.push_back(i / size);
    y.push_back(2.0 + 0.5 * (2 * (i / size) - 5) + 0.5 * (i % size - 2));
  }
  lm::data_table t;
  t.add_column("y", y);
  t.add_factor("g", group, {"a", "b", "c", "d", "e", "f"});
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::random_term("g");
  const lm::fitted_model f = lm::fit(m, t, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  const double sd = f.hyper_table().numbers("estimate")[0], sigma = constant(f, "sigma");
  const double kept = size * sd * sd / (size * sd * sd + sigma * sigma);
  // the trace of the matrix that takes the response to the means
  const lm::result_table k = f.degrees_of_freedom_table();
  double mean = 0.0, corrected = 0.0;
  for (std::size_t i = 0; i < k.row_count(); ++i)
    if (k.text("equation")[i] == "mu")
      mean += k.numbers("degrees_of_freedom")[i], corrected += k.numbers("corrected_degrees_of_freedom")[i];
  check_close("degrees of freedom of the means", mean, 1.0 + (groups - 1) * kept, 1e-10);
  CHECK(corrected > mean);
  CHECK(criterion(f, "marginal_aic", "degrees_of_freedom") == 3.0);  // two standard deviations and the constant
  CHECK(criterion(f, "conditional_aic_corrected") > criterion(f, "conditional_aic"));
  const lm::result_table by_col = f.degrees_of_freedom_by_column();
  REQUIRE(by_col.row_count() == 1);
  CHECK(by_col.text("grouping")[0] == "g");
  CHECK(by_col.text("equation")[0] == "mu");
  CHECK(by_col.text("column")[0] == "1");
  const std::size_t term_row = row_of(k, {{"equation", "mu"}, {"term", by_col.text("term")[0]}});
  for (const char* col : {"coefficients", "degrees_of_freedom", "corrected_degrees_of_freedom"})
    check_close(std::string("by_column ") + col, by_col.numbers(col)[0], k.numbers(col)[term_row], 1e-13);
}

TEST_CASE("inference: a lasso counts the coefficients that are not at their kink") {
  et::rng r(23);
  const int n = 60, p = 6;
  numbers y, x;
  for (int i = 0; i < n; ++i) {
    double mean = 1.0;
    for (int j = 0; j < p; ++j) {
      x.push_back(r.norm());
      mean += (j == 0 ? 1.5 : j == 1 ? -0.8 : 0.0) * x.back();
    }
    y.push_back(mean + 0.5 * r.norm());
  }
  lm::data_table t;
  t.add_column("y", y);
  t.add_matrix("X", x, n, p, lm::matrix_order::row_major);
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::penalized_term("X", lm::lasso_law({.lambda = lm::hold_value(20.0)}));
  const lm::fitted_model f =
      lm::fit(m, t, {.method = lm::fit_method::penalized_likelihood, .inner_tolerance = 1e-12});
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  const auto& states = f.coefficient_table().text("state");
  const auto kinks = std::ranges::count(states, "at_kink");
  REQUIRE(kinks > 0);
  check_close("degrees of freedom", degrees(f, "", "total"), static_cast<double>(states.size()) - static_cast<double>(kinks), 1e-12);
}

TEST_CASE("inference: a fit without an estimate has no degrees of freedom") {
  const linear_data d(40);
  const lm::fitted_model f = lm::fit(model_description_test::linear_regression(), d.table,
                                     {.outer_tolerance = 1e-12, .iteration_budget = 1});
  REQUIRE(f.certificate().state == lm::certificate_state::not_converged);
  CHECK(std::isnan(degrees(f, "", "total")));
  CHECK(std::isnan(criterion(f, "conditional_aic")));
  CHECK(std::isnan(criterion(f, "marginal_aic")));
}
