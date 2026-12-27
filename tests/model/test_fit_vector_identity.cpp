// Multivariate Gaussian and Student t with scaled_identity_structure().
#include "fit_vector_common.hpp"

#include <cmath>
#include <cstddef>
#include <numbers>

using namespace fit_vector_test;

TEST_CASE("fit: trivariate Gaussian with scaled identity matches closed form") {
  const vector_data v = sample(200, {1.0, 0.0, 0.0, 0.4, 0.8, 0.0, -0.3, 0.2, 1.1}, 3, 102);
  const double s2 = (v.covariance[0] + v.covariance[4] + v.covariance[8]) / 3.0;
  const matrix V = {s2, 0.0, 0.0, 0.0, s2, 0.0, 0.0, 0.0, s2};

  const lm::fitted_model f = fitted(v, lm::mvgaussian_distrib(lm::scaled_identity_structure()));
  check_close("scaled identity Gaussian log-likelihood", f.conditional_log_likelihood(), gaussian_maximum(v, V),
              value_bound);
  check_close("scaled identity Gaussian sd", free_value(f, "sd"), 0.5 * std::log(s2), estimate_bound);
}

TEST_CASE("fit: bivariate Student t with scaled identity matches textbook log-likelihood") {
  const vector_data v = sample(200, {1.0, 0.0, 0.5, 0.9}, 2, 103, true);
  const lm::fitted_model f = fitted(v, lm::mvstudent_distrib(lm::scaled_identity_structure()));

  const double mu0 = free_value(f, "a.mu");
  const double mu1 = free_value(f, "b.mu");
  const double log_sd = free_value(f, "sd");
  const double sd = std::exp(log_sd);
  const double nu = std::exp(free_value(f, "nu"));
  const double d = 2.0;
  const double constant_part = std::lgamma(0.5 * (nu + d)) - std::lgamma(0.5 * nu) -
                               0.5 * d * std::log(nu * std::numbers::pi) - d * log_sd;

  double sum = 0.0;
  for (std::size_t i = 0; i < static_cast<std::size_t>(v.n); ++i) {
    const double d0 = v.y[2 * i] - mu0;
    const double d1 = v.y[2 * i + 1] - mu1;
    const double q = d0 * d0 + d1 * d1;
    sum += constant_part - 0.5 * (nu + d) * std::log1p(q / (nu * sd * sd));
  }
  check_close("scaled identity Student t log-likelihood", f.conditional_log_likelihood(), sum, value_bound);
}
