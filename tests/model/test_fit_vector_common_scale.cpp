// Multivariate Gaussian with common_scale_structure(unstructured_correlation()) against closed-form estimates.
#include "fit_vector_common.hpp"

#include <cmath>

using namespace fit_vector_test;

TEST_CASE("fit: bivariate Gaussian with a common scale matches closed form") {
  const vector_data v = sample(200, {1.0, 0.0, 0.6, 0.9}, 2, 101);
  const lm::distrib_description law =
      lm::mvgaussian_distrib(lm::common_scale_structure(lm::unstructured_correlation()));
  CHECK(lm::form_text(lm::find_compiled_form(law).form.form) == "scaled(unstructured_correlation)");

  const double s2 = 0.5 * (v.covariance[0] + v.covariance[3]);
  const double r = 2.0 * v.covariance[1] / (v.covariance[0] + v.covariance[3]);
  const matrix V = {s2, s2 * r, s2 * r, s2};

  const lm::fitted_model f = fitted(v, law);
  check_close("common scale log-likelihood", f.conditional_log_likelihood(), gaussian_maximum(v, V), value_bound);
  check_close("common scale sd", free_value(f, "sd"), 0.5 * std::log(s2), estimate_bound);
  check_close("common scale correlation", free_value(f, "correlation"), std::atanh(r), estimate_bound);
  check_close("common scale a.mu", coefficient(f, "a.mu", "intercept"), v.mean[0], estimate_bound);
  check_close("common scale b.mu", coefficient(f, "b.mu", "intercept"), v.mean[1], estimate_bound);

  const lm::fitted_model full = fitted(v, lm::mvgaussian_distrib());
  check_close("unrestricted Gaussian log-likelihood", full.conditional_log_likelihood(),
              gaussian_maximum(v, v.covariance), value_bound);
}
