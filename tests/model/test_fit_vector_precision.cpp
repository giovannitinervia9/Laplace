// Precision-parameterized multivariate Gaussian and Student t fits, including rows with a missing component.
#include "fit_vector_common.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <utility>

using namespace fit_vector_test;

TEST_CASE("fit: trivariate precision Gaussian with unstructured precision matches inverse covariance") {
  const vector_data v = sample(200, {1.0, 0.0, 0.0, 0.4, 0.8, 0.0, -0.3, 0.2, 1.1}, 3, 102);
  const lm::fitted_model f = fitted(v, lm::mvgaussian2_distrib(lm::unstructured_structure()));
  check_close("mvgaussian2 unstructured log-likelihood", f.conditional_log_likelihood(),
              gaussian_maximum(v, v.covariance), value_bound);

  matrix L(9, 0.0);
  int idx = 1;
  for (std::size_t i = 0; i < 3; ++i) {
    for (std::size_t j = 0; j <= i; ++j) {
      const double theta = free_value(f, "precision[" + std::to_string(idx++) + "]");
      L[i * 3 + j] = (i == j) ? std::exp(theta) : theta;
    }
  }
  matrix Q(9, 0.0);
  for (std::size_t i = 0; i < 3; ++i)
    for (std::size_t j = 0; j < 3; ++j)
      for (std::size_t k = 0; k <= std::min(i, j); ++k) Q[i * 3 + j] += L[i * 3 + k] * L[j * 3 + k];

  for (std::size_t i = 0; i < 3; ++i) {
    for (std::size_t j = 0; j < 3; ++j) {
      double entry = 0.0;
      for (std::size_t k = 0; k < 3; ++k) entry += Q[i * 3 + k] * v.covariance[k * 3 + j];
      check_close("Q S [" + std::to_string(i) + "," + std::to_string(j) + "]", entry, i == j ? 1.0 : 0.0,
                  estimate_bound);
    }
  }
}

TEST_CASE("fit: bivariate precision Gaussian matches inverse covariance and opposite correlation sign") {
  const vector_data v = sample(200, {1.0, 0.0, 0.6, 0.9}, 2, 104);
  const lm::fitted_model f = fitted(v, lm::mvgaussian2_distrib());
  check_close("mvgaussian2 scaled log-likelihood", f.conditional_log_likelihood(), gaussian_maximum(v, v.covariance),
              value_bound);

  const matrix Q = invert(v.covariance, 2).inverse;
  check_close("root_precision[a]", free_value(f, "root_precision[a]"), 0.5 * std::log(Q[0]), estimate_bound);
  check_close("root_precision[b]", free_value(f, "root_precision[b]"), 0.5 * std::log(Q[3]), estimate_bound);
  const double pc = free_value(f, "precision_correlation");
  check_close("precision_correlation", pc, std::atanh(Q[1] / std::sqrt(Q[0] * Q[3])), estimate_bound);
  CHECK(v.covariance[1] * pc < 0.0);

  // the correlations of the coordinates, not those of the precision
  const double r = v.covariance[1] / std::sqrt(v.covariance[0] * v.covariance[3]);
  const lm::result_table c = f.correlation_table();
  REQUIRE(c.row_count() == 1);
  check_close("mvgaussian2 correlation", c.numbers("estimate")[0], r, estimate_bound);
  check_close("mvgaussian2 correlation, standard error", c.numbers("standard_error")[0], (1.0 - r * r) / std::sqrt(v.n),
              estimate_bound);
  check_close("mvgaussian2 fitted correlation",
              f.fitted_value_table({lm::predicted_correlations()}).numbers("correlation(a, b)")[0], r, estimate_bound);
}

TEST_CASE("fit: bivariate precision Student t agrees with scale-matrix Student t") {
  const vector_data v = sample(200, {1.0, 0.0, 0.6, 0.9}, 2, 105, true);
  const lm::fitted_model f1 = fitted(v, lm::mvstudent_distrib());
  const lm::fitted_model f2 = fitted(v, lm::mvstudent2_distrib());
  check_close("mvstudent2 vs mvstudent log-likelihood", f2.conditional_log_likelihood(),
              f1.conditional_log_likelihood(), value_bound);
  check_close("mvstudent2 vs mvstudent nu", free_value(f2, "nu"), free_value(f1, "nu"), estimate_bound);
}

TEST_CASE("fit: precision Gaussian with missing components agrees with covariance Gaussian") {
  const vector_data base = sample(200, {1.0, 0.0, 0.0, 0.4, 0.8, 0.0, -0.3, 0.2, 1.1}, 3, 102);
  const auto rows = static_cast<std::size_t>(base.n);
  numbers a(rows), b(rows), c(rows);
  for (std::size_t i = 0; i < rows; ++i) {
    a[i] = base.y[3 * i];
    b[i] = i < 20 ? std::numeric_limits<double>::quiet_NaN() : base.y[3 * i + 1];
    c[i] = base.y[3 * i + 2];
  }
  vector_data v = base;
  v.table = lm::data_table{};
  v.table.add_column("a", std::move(a));
  v.table.add_column("b", std::move(b));
  v.table.add_column("c", std::move(c));

  const lm::fitted_model f1 = fitted(v, lm::mvgaussian_distrib(lm::unstructured_structure()));
  const lm::fitted_model f2 = fitted(v, lm::mvgaussian2_distrib(lm::unstructured_structure()));
  check_close("missing-component precision vs covariance log-likelihood", f2.conditional_log_likelihood(),
              f1.conditional_log_likelihood(), value_bound);
}
