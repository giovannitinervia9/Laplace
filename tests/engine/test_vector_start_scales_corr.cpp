// Engine vector-response fit across variable scale ratios for the multivariate
// Gaussian with scaled unstructured correlation covariance.
#include "vector_start_scales.hpp"

#include <laplace/pdmat/unit_diagonal_scaled.hpp>

TEST_CASE("engine vector start scales: mvgaussian1 scaled correlation") {
  namespace ld = laplace::distrib;
  namespace lp = laplace::pdmat;
  using scaled_corr = lp::unit_diagonal_scaled_pdmat<lp::unstructured_corr_pdmat>;
  using mvg1_corr_t = ld::mvgaussian1_distrib<scaled_corr>;
  start_scales_test::check_scales<mvg1_corr_t, false>(
      "mvgaussian1 scaled corr", [](int d) { return mvg1_corr_t(scaled_corr(lp::unstructured_corr_pdmat(d))); }, 5);
}
