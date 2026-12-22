// Unit-level derivatives and expected Fisher information of mvgaussian2_distrib
// over unstructured_pdmat<log_cholesky_bijector>.
#include "mv_unit_common.hpp"

namespace {

using Distrib = laplace::distrib::mvgaussian2_distrib<mv_unit_test::log_chol>;

// Three times the errors measured on gcc, at least 4, in units of 2^-52 of the largest entry of the output:
// value, d1, d2, c3, C, n. c3 and n are sums over M of terms of both signs, which can cancel at random units.
constexpr double bound_kernel[6] = {4, 5, 4, 4, 5, 5};
constexpr double bound_blocks[6] = {4, 5, 6, 6, 5, 12};
constexpr double bound_random[6] = {4, 6, 6, 14, 15, 46};

}  // namespace

TEST_CASE("mv_unit mvgaussian2: against mpmath") {
  mv_unit_test::run_mpmath_check<Distrib>("gaussian", "prec", "mvgaussian2", bound_kernel, bound_blocks);
}

TEST_CASE("mv_unit mvgaussian2: against the blocks") {
  mv_unit_test::run_random_check<Distrib>("mvgaussian2", false, 2026122202ULL, bound_random);
}

TEST_CASE("mv_unit mvgaussian2: expected information") {
  mv_unit_test::check_expected_info<Distrib>("mvgaussian2", true, true);
}
