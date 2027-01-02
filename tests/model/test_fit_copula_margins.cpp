// A Gaussian copula with discrete margins and its correlations held at zero matches the separate univariate fits.
#include "copula_reference.hpp"

#include <string>

using namespace copula_reference_test;

namespace {

constexpr double estimate_bound = 1e-7;
constexpr double value_bound = 1e-13;

void check_pair(const lm::fitted_model& copula, const lm::fitted_model& apart, const std::string& copula_eq,
                const std::string& apart_eq, const std::string& label) {
  check_close(copula_eq + " " + label + " estimate", fit_test::coefficient(copula, copula_eq, label, "estimate"),
              fit_test::coefficient(apart, apart_eq, label, "estimate"), estimate_bound);
  check_close(copula_eq + " " + label + " standard_error",
              fit_test::coefficient(copula, copula_eq, label, "standard_error"),
              fit_test::coefficient(apart, apart_eq, label, "standard_error"), estimate_bound);
}

}  // namespace

TEST_CASE("fit: a copula with its correlations at zero is the three fits apart") {
  const count_data d(150, 14);
  lm::distrib_description law = lm::copula_distrib(
      {lm::named_distrib("gaussian1"), lm::named_distrib("poisson"), lm::named_distrib("bernoulli")},
      lm::unstructured_correlation());
  law.hold("correlation", 0.0);

  lm::model_description m;
  m.response({"g", "p", "b"}, law);
  m.parameter("g.mu") = lm::intercept_term() + lm::linear_term("x");
  m.parameter("p.mu") = lm::intercept_term() + lm::linear_term("x");
  m.parameter("b.mu") = lm::intercept_term() + lm::linear_term("x");
  const lm::fitted_model f = fitted_columns(m, d.table);

  const auto fit_one = [&](const std::string& col, const std::string& distrib_name) {
    lm::model_description one;
    one.response(col, lm::named_distrib(distrib_name));
    one.parameter("mu") = lm::intercept_term() + lm::linear_term("x");
    return fitted_columns(one, d.table);
  };
  const lm::fitted_model fg = fit_one("g", "gaussian1");
  const lm::fitted_model fp = fit_one("p", "poisson");
  const lm::fitted_model fb = fit_one("b", "bernoulli");

  REQUIRE(f.coefficient_table().row_count() ==
          fg.coefficient_table().row_count() + fp.coefficient_table().row_count() + fb.coefficient_table().row_count());
  check_pair(f, fg, "g.mu", "mu", "intercept");
  check_pair(f, fg, "g.mu", "mu", "x");
  check_pair(f, fg, "g.sigma", "sigma", "intercept");
  check_pair(f, fp, "p.mu", "mu", "intercept");
  check_pair(f, fp, "p.mu", "mu", "x");
  check_pair(f, fb, "b.mu", "mu", "intercept");
  check_pair(f, fb, "b.mu", "mu", "x");

  const double sum = fg.conditional_log_likelihood() + fp.conditional_log_likelihood() + fb.conditional_log_likelihood();
  check_close("log-likelihood sum", f.conditional_log_likelihood(), sum, value_bound);
}
