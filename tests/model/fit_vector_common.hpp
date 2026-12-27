// Shared helpers for the tests of fit() on vector laws: synthetic multivariate samples, symmetric positive definite
// inversion without pivoting, closed-form Gaussian log-likelihoods, and constant-parameter fits.
#pragma once

#include "fit_common.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

namespace fit_vector_test {

using namespace fit_test;

inline constexpr double value_bound = 1e-14;
inline constexpr double estimate_bound = 1e-8;

using matrix = std::vector<double>;

struct inverse_and_log_det {
  matrix inverse;
  double log_det;
};

// Gauss-Jordan inversion of a symmetric positive definite d x d matrix without pivoting.
inline inverse_and_log_det invert(matrix v, int d) {
  const auto n = static_cast<std::size_t>(d);
  matrix inv(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i) inv[i * n + i] = 1.0;
  double log_det = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double pivot = v[i * n + i];
    REQUIRE(pivot > 0.0);
    log_det += std::log(pivot);
    for (std::size_t j = 0; j < n; ++j) {
      v[i * n + j] /= pivot;
      inv[i * n + j] /= pivot;
    }
    for (std::size_t k = 0; k < n; ++k) {
      if (k == i) continue;
      const double factor = v[k * n + i];
      for (std::size_t j = 0; j < n; ++j) {
        v[k * n + j] -= factor * v[i * n + j];
        inv[k * n + j] -= factor * inv[i * n + j];
      }
    }
  }
  return {std::move(inv), log_det};
}

struct vector_data {
  int n = 0;
  int d = 0;
  numbers y;
  numbers mean;
  matrix covariance;
  lm::data_table table;
  labels names;
};

// Draws n rows m0 + factor z with optional heavy-tailed scaling, and computes sample means, covariance and data table.
inline vector_data sample(int n, const matrix& factor, int d, std::uint64_t seed, bool heavy = false) {
  static constexpr double m0[3] = {0.5, -1.0, 2.0};
  static constexpr const char* column_names[3] = {"a", "b", "c"};
  REQUIRE(d >= 1);
  REQUIRE(d <= 3);
  const auto rows = static_cast<std::size_t>(n);
  const auto cols = static_cast<std::size_t>(d);
  vector_data data;
  data.n = n;
  data.d = d;
  data.y.assign(rows * cols, 0.0);
  data.mean.assign(cols, 0.0);
  data.covariance.assign(cols * cols, 0.0);

  et::rng r(seed);
  std::vector<numbers> columns(cols, numbers(rows));
  numbers z(cols);
  for (std::size_t i = 0; i < rows; ++i) {
    const double scale = (heavy && r.unif() < 0.15) ? 3.0 : 1.0;
    for (std::size_t j = 0; j < cols; ++j) z[j] = r.norm();
    for (std::size_t j = 0; j < cols; ++j) {
      double s = 0.0;
      for (std::size_t k = 0; k <= j; ++k) s += factor[j * cols + k] * z[k];
      const double val = m0[j] + scale * s;
      data.y[i * cols + j] = val;
      columns[j][i] = val;
      data.mean[j] += val;
    }
  }
  for (std::size_t j = 0; j < cols; ++j) data.mean[j] /= static_cast<double>(n);
  for (std::size_t i = 0; i < rows; ++i) {
    for (std::size_t j = 0; j < cols; ++j) {
      const double dj = data.y[i * cols + j] - data.mean[j];
      for (std::size_t k = 0; k < cols; ++k)
        data.covariance[j * cols + k] += dj * (data.y[i * cols + k] - data.mean[k]);
    }
  }
  for (double& entry : data.covariance) entry /= static_cast<double>(n);
  for (std::size_t j = 0; j < cols; ++j) {
    data.names.emplace_back(column_names[j]);
    data.table.add_column(column_names[j], std::move(columns[j]));
  }
  return data;
}

// Maximum of the Gaussian log-likelihood with covariance matrix V, location at the sample means.
inline double gaussian_maximum(const vector_data& v, const matrix& covariance) {
  const auto inv = invert(covariance, v.d);
  const auto cols = static_cast<std::size_t>(v.d);
  double trace = 0.0;
  for (std::size_t i = 0; i < cols; ++i)
    for (std::size_t j = 0; j < cols; ++j) trace += inv.inverse[i * cols + j] * v.covariance[j * cols + i];
  return -0.5 * static_cast<double>(v.n) *
         (static_cast<double>(v.d) * std::log(2.0 * std::numbers::pi) + inv.log_det + trace);
}

// Fits a vector response with constant parameters by penalized likelihood and requires convergence.
inline lm::fitted_model fitted(const vector_data& v, const lm::distrib_description& law) {
  lm::model_description m;
  m.response(v.names, law);
  lm::fitted_model f = lm::fit(m, v.table, {.method = lm::fit_method::penalized_likelihood});
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  return f;
}

inline double free_value(const lm::fitted_model& f, const std::string& parameter) {
  return coefficient(f, parameter, "intercept");
}

}  // namespace fit_vector_test
