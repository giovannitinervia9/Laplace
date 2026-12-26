// Tests of unit_diagonal_scaled_pdmat over unit_diagonal_inverse_pdmat<ar1_pdmat>.
#include <doctest/doctest.h>

#include <laplace/pdmat/ar1.hpp>

#include "correlation_reference.hpp"
#include "scaled_inverse_common.hpp"

namespace lp = laplace::pdmat;
namespace sit = scaled_inverse_test;

namespace {

// About twice the errors measured with gcc, in units of 2^-52 of the largest entry with the scales taken out;
// rows M, M^-1, L, log det, columns orders 0 to 6.
constexpr double bound_inv_scaled_ar1[4][7] = {{4, 4, 4, 4, 4, 10, 17},
    {4, 4, 5, 18, 86, 110, 130},
    {4, 4, 4, 5.1, 9.4, 19, 36},
    {4.4, 4, 4, 4, 7.2, 7.8, 4}};
constexpr double bound_inv_scaled_ar1_common[4][7] = {{4, 4, 4, 4.4, 4.4, 10, 17},
    {4, 4, 5, 17, 89, 110, 130},
    {4, 4, 4, 6.1, 9.4, 18, 36},
    {4, 4, 4, 4, 7.2, 6.4, 4}};

}  // namespace

TEST_CASE("correlation structures: scaled unit_diagonal_inverse reference cases, AR(1)") {
  const auto s = sit::make_scaled_inverse(lp::ar1_pdmat(4));
  laplace_test_corr::check_case("inv_scaled_ar1", s, bound_inv_scaled_ar1, 4);

  const auto sc = sit::make_scaled_inverse(lp::ar1_pdmat(4), true);
  laplace_test_corr::check_case("inv_scaled_ar1_common", sc, bound_inv_scaled_ar1_common, 1);
}

TEST_CASE("correlation structures: scaled unit_diagonal_inverse scales and starts, AR(1)") {
  static_assert(lp::unit_diagonal_scaled_pdmat<lp::ar1_pdmat>::scale_sign == 1.0);

  const auto s = sit::make_scaled_inverse(lp::ar1_pdmat(4));
  sit::check_scales_and_starts(s, {0.2, -0.3, 0.5, -0.1, 0.4}, 1e-9);
  sit::check_scales_and_starts(s, {-7.1, 0.4, 6.9, -2.3, -1.2}, 1e-9);

  const auto sc = sit::make_scaled_inverse(lp::ar1_pdmat(4), true);
  sit::check_scales_and_starts(sc, {0.7, 0.4}, 1e-9);
  sit::check_scales_and_starts(sc, {-6.3, -1.2}, 1e-9);
}
