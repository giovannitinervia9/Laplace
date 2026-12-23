// Unit-level derivatives and expected Fisher information of mvgaussian1_distrib
// over unstructured_pdmat<log_cholesky_bijector>.
#include "mv_unit_common.hpp"

namespace {

using Distrib = laplace::distrib::mvgaussian1_distrib<mv_unit_test::log_chol>;

// Three times the errors measured on gcc, at least 4, in units of 2^-52 of the largest entry of the output:
// value, d1, d2, c3, C, n. c3 and n are sums over M of terms of both signs, which can cancel at random units.
constexpr double bound_kernel[6] = {5, 9, 7, 9, 9, 10};
constexpr double bound_blocks[6] = {4, 9, 10, 19, 9, 60};
constexpr double bound_random[6] = {4, 7, 9, 27, 12, 145};

}  // namespace

TEST_CASE("mv_unit mvgaussian1: against mpmath") {
  mv_unit_test::run_mpmath_check<Distrib>("gaussian", "cov", "mvgaussian1", bound_kernel, bound_blocks);
}

TEST_CASE("mv_unit mvgaussian1: against the blocks") {
  mv_unit_test::run_random_check<Distrib>("mvgaussian1", false, 2026122201ULL, bound_random);
}

TEST_CASE("mv_unit mvgaussian1: expected information") {
  mv_unit_test::check_expected_info<Distrib>("mvgaussian1", true, false);
}
