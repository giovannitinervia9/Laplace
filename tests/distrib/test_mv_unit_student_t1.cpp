// Unit-level derivatives and expected Fisher information of mvstudent_t1_distrib
// over unstructured_pdmat<log_cholesky_bijector>.
#include "mv_unit_common.hpp"

namespace {

using Distrib = laplace::distrib::mvstudent_t1_distrib<mv_unit_test::log_chol>;

// Three times the errors measured on gcc, at least 4, in units of 2^-52 of the largest entry of the output:
// value, d1, d2, c3, C, n. c3 and n are sums over M of terms of both signs, which can cancel at random units.
constexpr double bound_kernel[6] = {4, 7, 9, 133, 38, 144};
constexpr double bound_blocks[6] = {4, 7, 6, 33, 11, 116};
constexpr double bound_random[6] = {4, 12, 13, 69, 18, 2655};

}  // namespace

TEST_CASE("mv_unit mvstudent_t1: against mpmath") {
  mv_unit_test::run_mpmath_check<Distrib>("student_t", "cov", "mvstudent_t1", bound_kernel, bound_blocks);
}

TEST_CASE("mv_unit mvstudent_t1: against the blocks") {
  mv_unit_test::run_random_check<Distrib>("mvstudent_t1", true, 2026122203ULL, bound_random);
}

TEST_CASE("mv_unit mvstudent_t1: expected information") {
  mv_unit_test::check_expected_info<Distrib>("mvstudent_t1", false, false);
}
