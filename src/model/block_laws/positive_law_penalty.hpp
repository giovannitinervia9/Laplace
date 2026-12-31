// The penalty on the logarithms of independent positive effects, with the mean of the law among its hyperparameters. Private
// to src/model/block_laws.
#pragma once

#include "penalty_units.hpp"

#include <laplace/distrib/core.hpp>
#include <laplace/penalty/core.hpp>

#include <algorithm>
#include <memory>

namespace laplace::model::detail_block {

// Minus the log-density of `size` independent coefficients with the law D, whose parameters are all hyperparameters, the
// location first. penalty::distrib_penalty holds the location at a number.
template <class D>
struct positive_law_penalty {
  static constexpr penalty::penalty_normalization normalization = penalty::penalty_normalization::proper;
  static constexpr int beta_regularity = distrib::infinitely_smooth;
  static constexpr penalty::penalty_kink_geometry kinks = penalty::penalty_kink_geometry::none;
  static constexpr penalty::penalty_kink_slope_kind kink_slope_kind = penalty::penalty_kink_slope_kind::none;
  static constexpr penalty::penalty_prox_kind prox = penalty::penalty_prox_kind::none;
  static constexpr penalty::penalty_structure structure = penalty::penalty_structure::separable;
  static constexpr int theta_regularity = distrib::infinitely_smooth;
  static constexpr bool q_linear_in_theta = false;
  static constexpr penalty::penalty_scale_mixture scale_mixture = penalty::penalty_scale_mixture::none;
  using state_type = D;

  int size = 0;

  int dim() const { return size; }
  int theta_size() const { return D::n_params; }
  int state_size() const { return 0; }
  int scratch_size() const { return 0; }
  D theta_state(const double* theta, double*) const { return distrib::distrib_with_params(D{}, theta); }
  double weak_convexity(const double*) const { return 0.0; }  // the logarithms of a gamma, a Weibull and a lognormal have log-concave laws

  double value(const D& law, const double* b, double*) const {
    double sum = 0.0;
    for (int j = 0; j < size; ++j) sum -= law.logpdf(b[j]);
    return sum;
  }

  // One number for each coefficient, or their sum when J is 0.
  template <int J, int K>
  bool value_dbeta_dk(const D& law, const double* b, const int* idx, double* out, double*) const {
    std::fill(out, out + (J == 0 ? 1 : size), 0.0);
    for (int j = 0; j < size; ++j) {
      const auto t = law.template logpdf_dy_dk<J, K>(b[j]);
      if constexpr (K == 0) {
        out[J == 0 ? 0 : j] -= t[0];
      } else {
        int tuple[K];
        std::copy(idx, idx + K, tuple);
        out[J == 0 ? 0 : j] -= t[distrib::sym_tensor_position<D::n_params, K>(tuple)];
      }
    }
    return true;
  }

  void start_value(const double* theta, double* b) const { std::fill(b, b + size, theta[0]); }
};

template <class D>
penalty_pointer positive_law(const shared_numbers& n) {
  return std::make_shared<engine::penalty_evaluator_of<positive_law_penalty<D>>>(positive_law_penalty<D>{n->size});
}

}  // namespace laplace::model::detail_block
