// Trivariate Gaussian fits across diagonal, factor, compound symmetry, graph, AR(1) and Toeplitz structures.
#include "fit_vector_common.hpp"

#include <cmath>
#include <cstddef>
#include <cstdlib>

using namespace fit_vector_test;

namespace {

vector_data structure_sample() {
  return sample(200, {1.0, 0.0, 0.0, 0.5, 0.8, 0.0, 0.4, 0.3, 0.9}, 3, 106);
}

matrix diagonal_of(const matrix& s) { return {s[0], 0.0, 0.0, 0.0, s[4], 0.0, 0.0, 0.0, s[8]}; }

}  // namespace

TEST_CASE("fit: trivariate Gaussian diagonal and one-factor structures") {
  const vector_data v = structure_sample();
  const lm::fitted_model f_diag = fitted(v, lm::mvgaussian_distrib(lm::diagonal_structure()));
  check_close("diagonal log-likelihood", f_diag.conditional_log_likelihood(),
              gaussian_maximum(v, diagonal_of(v.covariance)), value_bound);

  const lm::fitted_model f_factor = fitted(v, lm::mvgaussian_distrib(lm::factor_structure(1)));
  check_close("one-factor log-likelihood", f_factor.conditional_log_likelihood(),
              gaussian_maximum(v, v.covariance), value_bound);
}

TEST_CASE("fit: trivariate Gaussian common scale with compound symmetry") {
  const vector_data v = structure_sample();
  const double tr = v.covariance[0] + v.covariance[4] + v.covariance[8];
  const double s2 = tr / 3.0;
  const double r = (v.covariance[1] + v.covariance[2] + v.covariance[5]) / tr;
  const matrix V = {s2, s2 * r, s2 * r, s2 * r, s2, s2 * r, s2 * r, s2 * r, s2};

  const lm::fitted_model f =
      fitted(v, lm::mvgaussian_distrib(lm::common_scale_structure(lm::compound_symmetry_correlation())));
  check_close("compound symmetry log-likelihood", f.conditional_log_likelihood(), gaussian_maximum(v, V), value_bound);
}

TEST_CASE("fit: trivariate Gaussian scaled graph correlation") {
  const vector_data v = structure_sample();
  const lm::fitted_model f_full =
      fitted(v, lm::mvgaussian_distrib(lm::scaled_structure(lm::graph_correlation({{1, 2}, {1, 3}, {2, 3}}))));
  check_close("full graph log-likelihood", f_full.conditional_log_likelihood(), gaussian_maximum(v, v.covariance),
              value_bound);

  const lm::fitted_model f_empty =
      fitted(v, lm::mvgaussian_distrib(lm::scaled_structure(lm::graph_correlation({}))));
  check_close("empty graph log-likelihood", f_empty.conditional_log_likelihood(),
              gaussian_maximum(v, diagonal_of(v.covariance)), value_bound);
}

TEST_CASE("fit: trivariate Gaussian scaled AR(1) and Toeplitz correlations") {
  const vector_data v = structure_sample();
  const lm::fitted_model f_ar1 = fitted(v, lm::mvgaussian_distrib(lm::scaled_structure(lm::ar1_correlation())));
  const double sd[3] = {std::exp(free_value(f_ar1, "sd[a]")), std::exp(free_value(f_ar1, "sd[b]")),
                        std::exp(free_value(f_ar1, "sd[c]"))};
  const double rho = std::tanh(free_value(f_ar1, "correlation"));
  matrix V_ar1(9, 0.0);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      V_ar1[static_cast<std::size_t>(i * 3 + j)] = sd[i] * sd[j] * std::pow(rho, std::abs(i - j));
  check_close("ar1 log-likelihood", f_ar1.conditional_log_likelihood(), gaussian_maximum(v, V_ar1), value_bound);

  const lm::fitted_model f_toep = fitted(v, lm::mvgaussian_distrib(lm::scaled_structure(lm::toeplitz_correlation())));
  const double ll_toep = f_toep.conditional_log_likelihood();
  CHECK(ll_toep >= f_ar1.conditional_log_likelihood() - 1e-9);
  CHECK(ll_toep <= gaussian_maximum(v, v.covariance) + 1e-9);
}
