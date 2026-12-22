// Unit-level derivatives and expected Fisher information of mvstudent_t2_distrib
// over unstructured_pdmat<log_cholesky_bijector>.
#include "mv_unit_common.hpp"

namespace {

using Distrib = laplace::distrib::mvstudent_t2_distrib<mv_unit_test::log_chol>;

// Three times the errors measured on gcc, at least 4, in units of 2^-52 of the largest entry of the output:
// value, d1, d2, c3, C, n. c3 and n are sums over M of terms of both signs, which can cancel at random units.
constexpr double bound_kernel[6] = {4, 4, 7, 21, 15, 65};
constexpr double bound_blocks[6] = {4, 4, 5, 12, 7, 101};
constexpr double bound_random[6] = {4, 9, 11, 257, 24, 165};

}  // namespace

TEST_CASE("mv_unit mvstudent_t2: against mpmath") {
  mv_unit_test::run_mpmath_check<Distrib>("student_t", "prec", "mvstudent_t2", bound_kernel, bound_blocks);
}

TEST_CASE("mv_unit mvstudent_t2: against the blocks") {
  mv_unit_test::run_random_check<Distrib>("mvstudent_t2", true, 2026122204ULL, bound_random);
}

TEST_CASE("mv_unit mvstudent_t2: expected information") {
  mv_unit_test::check_expected_info<Distrib>("mvstudent_t2", false, true);
}
