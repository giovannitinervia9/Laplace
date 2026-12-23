// Unit kernels of mvstudent_t1 and mvstudent_t2 over D R D, D diagonal and R a correlation structure,
// against mpmath and against the block kernel.
#include "structured_unit_common.hpp"

namespace {

namespace ld = laplace::distrib;
namespace lp = laplace::pdmat;
namespace sut = structured_unit_test;

// Three times the errors measured on gcc, at least 4, in units of 2^-52 of the largest entry of the
// output: value, d1, d2, c3, C, n. n is a sum of terms of both signs, which can cancel.
constexpr double bound_mpmath[6] = {4, 6, 39, 20, 21, 60};
constexpr double bound_mpmath_blocks[6] = {4, 4, 17, 12, 12, 142};
constexpr double bound_blocks[6] = {6, 16, 29, 85, 105, 1815};

}  // namespace

TEST_CASE("mv_unit scaled mvstudent_t1: against mpmath") {
  sut::check_mpmath<ld::mvstudent_t1_distrib<sut::scaled<lp::ar1_pdmat>>>(
      "student_t", "cov_scaled_ar1", "cov scaled_ar1", bound_mpmath, bound_mpmath_blocks,
      [](int d) { return sut::scaled<lp::ar1_pdmat>(lp::ar1_pdmat(d)); });
  sut::check_mpmath<ld::mvstudent_t1_distrib<sut::scaled<lp::compound_symmetry_pdmat>>>(
      "student_t", "cov_common_scaled_compound_symmetry", "cov common_scaled_compound_symmetry", bound_mpmath,
      bound_mpmath_blocks,
      [](int d) { return sut::scaled<lp::compound_symmetry_pdmat>(lp::compound_symmetry_pdmat(d), true); });
}

TEST_CASE("mv_unit scaled mvstudent_t1: against the blocks") {
  sut::check_blocks<ld::mvstudent_t1_distrib<sut::scaled<sut::corr>>>(
      "cov scaled_corr", {2, 3}, true, 2026122332ULL, bound_blocks,
      [](int d) { return sut::scaled<sut::corr>(sut::corr(d)); });
  sut::check_blocks<ld::mvstudent_t1_distrib<sut::scaled<lp::ar1_pdmat>>>(
      "cov scaled_ar1", {1, 4}, true, 2026122333ULL, bound_blocks,
      [](int d) { return sut::scaled<lp::ar1_pdmat>(lp::ar1_pdmat(d)); });
  sut::check_blocks<ld::mvstudent_t1_distrib<sut::scaled<lp::ar1_pdmat>>>(
      "cov common_scaled_ar1", {2, 4}, true, 2026122334ULL, bound_blocks,
      [](int d) { return sut::scaled<lp::ar1_pdmat>(lp::ar1_pdmat(d), true); });
}

TEST_CASE("mv_unit scaled mvstudent_t2: against mpmath") {
  sut::check_mpmath<ld::mvstudent_t2_distrib<sut::scaled<lp::ar1_pdmat>>>(
      "student_t", "prec_scaled_ar1", "prec scaled_ar1", bound_mpmath, bound_mpmath_blocks,
      [](int d) { return sut::scaled<lp::ar1_pdmat>(lp::ar1_pdmat(d)); });
  sut::check_mpmath<ld::mvstudent_t2_distrib<sut::scaled<lp::compound_symmetry_pdmat>>>(
      "student_t", "prec_common_scaled_compound_symmetry", "prec common_scaled_compound_symmetry", bound_mpmath,
      bound_mpmath_blocks,
      [](int d) { return sut::scaled<lp::compound_symmetry_pdmat>(lp::compound_symmetry_pdmat(d), true); });
}

TEST_CASE("mv_unit scaled mvstudent_t2: against the blocks") {
  sut::check_blocks<ld::mvstudent_t2_distrib<sut::scaled<sut::corr>>>(
      "prec scaled_corr", {2, 3}, true, 2026122335ULL, bound_blocks,
      [](int d) { return sut::scaled<sut::corr>(sut::corr(d)); });
  sut::check_blocks<ld::mvstudent_t2_distrib<sut::scaled<lp::ar1_pdmat>>>(
      "prec scaled_ar1", {1, 4}, true, 2026122336ULL, bound_blocks,
      [](int d) { return sut::scaled<lp::ar1_pdmat>(lp::ar1_pdmat(d)); });
  sut::check_blocks<ld::mvstudent_t2_distrib<sut::scaled<lp::ar1_pdmat>>>(
      "prec common_scaled_ar1", {2, 4}, true, 2026122337ULL, bound_blocks,
      [](int d) { return sut::scaled<lp::ar1_pdmat>(lp::ar1_pdmat(d), true); });
}
