// Unit kernels of mvgaussian1 and mvgaussian2 over D R D, D diagonal and R a correlation structure,
// against mpmath and against the block kernel.
#include "structured_unit_common.hpp"

namespace {

namespace ld = laplace::distrib;
namespace lp = laplace::pdmat;
namespace sut = structured_unit_test;

// Three times the errors measured on gcc, at least 4, in units of 2^-52 of the largest entry of the
// output: value, d1, d2, c3, C, n. n is a sum of terms of both signs, which can cancel.
constexpr double bound_mpmath[6] = {4, 4, 4, 11, 11, 8};
constexpr double bound_mpmath_blocks[6] = {4, 4, 8, 7, 8, 31};
constexpr double bound_blocks[6] = {6, 19, 12, 37, 32, 816};

}  // namespace

TEST_CASE("mv_unit scaled mvgaussian1: against mpmath") {
  sut::check_mpmath<ld::mvgaussian1_distrib<sut::scaled<lp::ar1_pdmat>>>(
      "gaussian", "cov_scaled_ar1", "cov scaled_ar1", bound_mpmath, bound_mpmath_blocks,
      [](int d) { return sut::scaled<lp::ar1_pdmat>(lp::ar1_pdmat(d)); });
  sut::check_mpmath<ld::mvgaussian1_distrib<sut::scaled<lp::compound_symmetry_pdmat>>>(
      "gaussian", "cov_common_scaled_compound_symmetry", "cov common_scaled_compound_symmetry", bound_mpmath,
      bound_mpmath_blocks,
      [](int d) { return sut::scaled<lp::compound_symmetry_pdmat>(lp::compound_symmetry_pdmat(d), true); });
}

TEST_CASE("mv_unit scaled mvgaussian1: against the blocks") {
  sut::check_blocks<ld::mvgaussian1_distrib<sut::scaled<sut::corr>>>(
      "cov scaled_corr", {2, 3}, false, 2026122326ULL, bound_blocks,
      [](int d) { return sut::scaled<sut::corr>(sut::corr(d)); });
  sut::check_blocks<ld::mvgaussian1_distrib<sut::scaled<lp::ar1_pdmat>>>(
      "cov scaled_ar1", {1, 4}, false, 2026122327ULL, bound_blocks,
      [](int d) { return sut::scaled<lp::ar1_pdmat>(lp::ar1_pdmat(d)); });
  sut::check_blocks<ld::mvgaussian1_distrib<sut::scaled<lp::ar1_pdmat>>>(
      "cov common_scaled_ar1", {2, 4}, false, 2026122328ULL, bound_blocks,
      [](int d) { return sut::scaled<lp::ar1_pdmat>(lp::ar1_pdmat(d), true); });
}

TEST_CASE("mv_unit scaled mvgaussian2: against mpmath") {
  sut::check_mpmath<ld::mvgaussian2_distrib<sut::scaled<lp::ar1_pdmat>>>(
      "gaussian", "prec_scaled_ar1", "prec scaled_ar1", bound_mpmath, bound_mpmath_blocks,
      [](int d) { return sut::scaled<lp::ar1_pdmat>(lp::ar1_pdmat(d)); });
  sut::check_mpmath<ld::mvgaussian2_distrib<sut::scaled<lp::compound_symmetry_pdmat>>>(
      "gaussian", "prec_common_scaled_compound_symmetry", "prec common_scaled_compound_symmetry", bound_mpmath,
      bound_mpmath_blocks,
      [](int d) { return sut::scaled<lp::compound_symmetry_pdmat>(lp::compound_symmetry_pdmat(d), true); });
}

TEST_CASE("mv_unit scaled mvgaussian2: against the blocks") {
  sut::check_blocks<ld::mvgaussian2_distrib<sut::scaled<sut::corr>>>(
      "prec scaled_corr", {2, 3}, false, 2026122329ULL, bound_blocks,
      [](int d) { return sut::scaled<sut::corr>(sut::corr(d)); });
  sut::check_blocks<ld::mvgaussian2_distrib<sut::scaled<lp::ar1_pdmat>>>(
      "prec scaled_ar1", {1, 4}, false, 2026122330ULL, bound_blocks,
      [](int d) { return sut::scaled<lp::ar1_pdmat>(lp::ar1_pdmat(d)); });
  sut::check_blocks<ld::mvgaussian2_distrib<sut::scaled<lp::ar1_pdmat>>>(
      "prec common_scaled_ar1", {2, 4}, false, 2026122331ULL, bound_blocks,
      [](int d) { return sut::scaled<lp::ar1_pdmat>(lp::ar1_pdmat(d), true); });
}
