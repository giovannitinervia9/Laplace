// Unit kernels of mvpowerexp1 and mvpowerexp2 over D R D, D diagonal and R a correlation structure,
// against mpmath and against the block kernel.
#include "mv_unit_powerexp_common.hpp"

#include <laplace/pdmat/unit_diagonal_inverse.hpp>

namespace {

namespace ld = laplace::distrib;
namespace lp = laplace::pdmat;
namespace sut = structured_unit_test;
namespace pet = mv_unit_powerexp_test;

using scaled_inverse_ar1 = sut::scaled<lp::unit_diagonal_inverse_pdmat<lp::ar1_pdmat>>;

constexpr double bound_mpmath[6] = {9.0, 10.0, 10.0, 15.0, 15.0, 15.0};
constexpr double bound_mpmath_blocks[6] = {6.0, 7.0, 8.0, 27.0, 10.0, 160.0};
constexpr double bound_blocks[6] = {18.0, 26.0, 17.0, 51.0, 43.0, 175.0};
constexpr double bound_inverse[6] = {24.0, 25.0, 26.0, 47.0, 33.0, 1280.0};

}  // namespace

TEST_CASE("mv_unit scaled mvpowerexp1: against mpmath") {
  pet::check_mpmath<ld::mvpowerexp1_distrib<sut::scaled<lp::ar1_pdmat>>>(
      "cov_scaled_ar1", "cov scaled_ar1", bound_mpmath, bound_mpmath_blocks,
      [](int d) { return sut::scaled<lp::ar1_pdmat>(lp::ar1_pdmat(d)); });
  pet::check_mpmath<ld::mvpowerexp1_distrib<sut::scaled<lp::compound_symmetry_pdmat>>>(
      "cov_common_scaled_compound_symmetry", "cov common_scaled_compound_symmetry", bound_mpmath, bound_mpmath_blocks,
      [](int d) { return sut::scaled<lp::compound_symmetry_pdmat>(lp::compound_symmetry_pdmat(d), true); });
}

TEST_CASE("mv_unit scaled mvpowerexp1: against the blocks") {
  pet::check_random<ld::mvpowerexp1_distrib<sut::scaled<sut::corr>>>(
      "cov scaled_corr", {2, 3}, 2026122611ULL, bound_blocks,
      [](int d) { return sut::scaled<sut::corr>(sut::corr(d)); });
  pet::check_random<ld::mvpowerexp1_distrib<sut::scaled<lp::ar1_pdmat>>>(
      "cov scaled_ar1", {1, 4}, 2026122612ULL, bound_blocks,
      [](int d) { return sut::scaled<lp::ar1_pdmat>(lp::ar1_pdmat(d)); });
  pet::check_random<ld::mvpowerexp1_distrib<sut::scaled<lp::ar1_pdmat>>>(
      "cov common_scaled_ar1", {2, 4}, 2026122613ULL, bound_blocks,
      [](int d) { return sut::scaled<lp::ar1_pdmat>(lp::ar1_pdmat(d), true); });
}

TEST_CASE("mv_unit scaled mvpowerexp2: against mpmath") {
  pet::check_mpmath<ld::mvpowerexp2_distrib<sut::scaled<lp::ar1_pdmat>>>(
      "prec_scaled_ar1", "prec scaled_ar1", bound_mpmath, bound_mpmath_blocks,
      [](int d) { return sut::scaled<lp::ar1_pdmat>(lp::ar1_pdmat(d)); });
  pet::check_mpmath<ld::mvpowerexp2_distrib<sut::scaled<lp::compound_symmetry_pdmat>>>(
      "prec_common_scaled_compound_symmetry", "prec common_scaled_compound_symmetry", bound_mpmath, bound_mpmath_blocks,
      [](int d) { return sut::scaled<lp::compound_symmetry_pdmat>(lp::compound_symmetry_pdmat(d), true); });
}

TEST_CASE("mv_unit scaled mvpowerexp2: against the blocks") {
  pet::check_random<ld::mvpowerexp2_distrib<sut::scaled<sut::corr>>>(
      "prec scaled_corr", {2, 3}, 2026122614ULL, bound_blocks,
      [](int d) { return sut::scaled<sut::corr>(sut::corr(d)); });
  pet::check_random<ld::mvpowerexp2_distrib<sut::scaled<lp::ar1_pdmat>>>(
      "prec scaled_ar1", {1, 4}, 2026122615ULL, bound_blocks,
      [](int d) { return sut::scaled<lp::ar1_pdmat>(lp::ar1_pdmat(d)); });
  pet::check_random<ld::mvpowerexp2_distrib<sut::scaled<lp::ar1_pdmat>>>(
      "prec common_scaled_ar1", {2, 4}, 2026122616ULL, bound_blocks,
      [](int d) { return sut::scaled<lp::ar1_pdmat>(lp::ar1_pdmat(d), true); });
}

TEST_CASE("mv_unit scaled mvpowerexp: against the blocks where the inverse has unit diagonal") {
  const auto structure = [](int d) {
    return scaled_inverse_ar1(lp::unit_diagonal_inverse_pdmat<lp::ar1_pdmat>(lp::ar1_pdmat(d)));
  };
  pet::check_random<ld::mvpowerexp1_distrib<scaled_inverse_ar1>>("cov scaled_inv_ar1", {2, 4}, 2026122617ULL,
                                                                 bound_inverse, structure);
  pet::check_random<ld::mvpowerexp2_distrib<scaled_inverse_ar1>>("prec scaled_inv_ar1", {2, 4}, 2026122618ULL,
                                                                 bound_inverse, structure);
}
