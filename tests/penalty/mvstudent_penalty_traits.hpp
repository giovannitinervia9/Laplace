// Test-only header declaring, for the tests and the benchmark only, the penalty
// descriptors of the multivariate Student law over a scaled identity, which the
// library does not declare.
#pragma once

#include <laplace/distrib/mvstudent_t1.hpp>
#include <laplace/pdmat/scaled_identity.hpp>
#include <laplace/penalty/distrib_penalty.hpp>

#include <cmath>

namespace laplace::penalty {

template <>
struct distrib_penalty_traits<distrib::mvstudent_t1_distrib<pdmat::scaled_identity_pdmat>> {
  static constexpr int beta_regularity = distrib::infinitely_smooth;
  static constexpr penalty_kink_geometry kinks = penalty_kink_geometry::none;
  static constexpr penalty_kink_slope_kind kink_slope_kind = penalty_kink_slope_kind::none;
  static constexpr penalty_structure structure = penalty_structure::coupled;
  static constexpr int theta_regularity = distrib::infinitely_smooth;
  static constexpr bool q_linear_in_theta = false;
  static constexpr penalty_scale_mixture scale_mixture = penalty_scale_mixture::none;
  // -log p = ((nu + d) / 2) log(1 + |beta|^2 / (nu s^2)) + const: its least curvature, along the radius at
  // |beta|^2 = 3 nu s^2, is -(nu + d) / (8 nu s^2); theta = (log s, nu)
  LAPLACE_HD static double weak_convexity(const distrib::mvstudent_t1_distrib<pdmat::scaled_identity_pdmat>& m,
                                          const double* theta) {
    const double nu = theta[1], s2 = std::exp(2.0 * theta[0]);
    return (nu + m.structure.dim) / (8.0 * nu * s2);
  }
};

}  // namespace laplace::penalty
