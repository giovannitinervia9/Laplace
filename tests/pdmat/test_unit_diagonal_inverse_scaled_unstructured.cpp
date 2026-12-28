// Tests of unit_diagonal_scaled_pdmat over unit_diagonal_inverse_pdmat<unstructured_corr_pdmat>.
#include <doctest/doctest.h>

#include <laplace/pdmat/unstructured.hpp>

#include "correlation_reference.hpp"
#include "scaled_inverse_common.hpp"

namespace lp = laplace::pdmat;
namespace sit = scaled_inverse_test;

namespace {

// Where the errors on the card are larger, 1.5 times those.
// About twice the errors measured with gcc, in units of 2^-52 of the largest entry with the scales taken out;
// rows M, M^-1, L, log det, columns orders 0 to 6.
constexpr double bound_inv_scaled_corr[4][7] = {{4, 4, 4, 5.6, 11, 23, 38},
    {4, 4, 4, 21, 56, 58, 250},
    {4, 4, 4, 4.3, 36, 160, 520},
    {15, 4, 4, 25, 79, 59, 36}};

}  // namespace

TEST_CASE("correlation structures: scaled unit_diagonal_inverse reference cases, unstructured") {
  const auto s = sit::make_scaled_inverse(lp::unstructured_corr_pdmat(3));
  laplace_test_corr::check_case("inv_scaled_corr", s, bound_inv_scaled_corr, 3);
}

TEST_CASE("correlation structures: scaled unit_diagonal_inverse scales and starts, unstructured") {
  const auto s = sit::make_scaled_inverse(lp::unstructured_corr_pdmat(3));
  sit::check_scales_and_starts(s, {0.2, -0.3, 0.5, 0.2, -0.4, 0.5}, 1e-9);
  sit::check_scales_and_starts(s, {-7.0, 0.6, 7.1, 0.2, -0.4, 0.5}, 1e-9);
}
