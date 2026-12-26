// Unit kernels of mvpowerexp1 and mvpowerexp2 over structures mapped to log-Cholesky coordinates,
// against mpmath and against the block kernel.
#include "mv_unit_powerexp_common.hpp"

#include <type_traits>

namespace {

namespace ld = laplace::distrib;
namespace lp = laplace::pdmat;
namespace sut = structured_unit_test;
namespace pet = mv_unit_powerexp_test;

template <class Law>
inline constexpr bool uses_blocks = std::is_base_of_v<ld::mv_unit_block_kernel<Law>, ld::mv_unit_kernel<Law>>;
static_assert(!uses_blocks<ld::mvpowerexp1_distrib<lp::diagonal_pdmat>>);
static_assert(uses_blocks<ld::mvpowerexp1_distrib<lp::ar1_pdmat>>);

constexpr double bound_mpmath[6] = {4.0, 8.0, 6.0, 34.0, 26.0, 105.0};
constexpr double bound_mpmath_blocks[6] = {4.0, 4.0, 5.0, 40.0, 28.0, 210.0};
constexpr double bound_blocks[6] = {32.0, 32.0, 46.0, 63.0, 53.0, 3400.0};

}  // namespace

TEST_CASE("mv_unit structured mvpowerexp1: against mpmath") {
  pet::check_mpmath<ld::mvpowerexp1_distrib<lp::diagonal_pdmat>>(
      "cov_diagonal", "cov diagonal", bound_mpmath, bound_mpmath_blocks,
      [](int d) { return lp::diagonal_pdmat(d); });
  pet::check_mpmath<ld::mvpowerexp1_distrib<lp::factor_analytic_pdmat>>(
      "cov_factor_analytic", "cov factor_analytic", bound_mpmath, bound_mpmath_blocks,
      [](int d) { return lp::factor_analytic_pdmat(d, 1); });
  pet::check_mpmath<ld::mvpowerexp1_distrib<sut::matrix_log>>(
      "cov_matrix_log", "cov matrix_log", bound_mpmath, bound_mpmath_blocks,
      [](int d) { return sut::matrix_log(d); });
}

TEST_CASE("mv_unit structured mvpowerexp1: against the blocks") {
  pet::check_random<ld::mvpowerexp1_distrib<lp::diagonal_pdmat>>(
      "cov diagonal", {1, 2, 4}, 2026122621ULL, bound_blocks,
      [](int d) { return lp::diagonal_pdmat(d); });
  pet::check_random<ld::mvpowerexp1_distrib<lp::factor_analytic_pdmat>>(
      "cov factor_analytic", {3}, 2026122622ULL, bound_blocks,
      [](int d) { return lp::factor_analytic_pdmat(d, 1); });
  pet::check_random<ld::mvpowerexp1_distrib<sut::matrix_log>>(
      "cov matrix_log", {2, 3}, 2026122623ULL, bound_blocks,
      [](int d) { return sut::matrix_log(d); });
}

TEST_CASE("mv_unit structured mvpowerexp2: against mpmath") {
  pet::check_mpmath<ld::mvpowerexp2_distrib<lp::diagonal_pdmat>>(
      "prec_diagonal", "prec diagonal", bound_mpmath, bound_mpmath_blocks,
      [](int d) { return lp::diagonal_pdmat(d); });
  pet::check_mpmath<ld::mvpowerexp2_distrib<lp::factor_analytic_pdmat>>(
      "prec_factor_analytic", "prec factor_analytic", bound_mpmath, bound_mpmath_blocks,
      [](int d) { return lp::factor_analytic_pdmat(d, 1); });
  pet::check_mpmath<ld::mvpowerexp2_distrib<sut::matrix_log>>(
      "prec_matrix_log", "prec matrix_log", bound_mpmath, bound_mpmath_blocks,
      [](int d) { return sut::matrix_log(d); });
}

TEST_CASE("mv_unit structured mvpowerexp2: against the blocks") {
  pet::check_random<ld::mvpowerexp2_distrib<lp::diagonal_pdmat>>(
      "prec diagonal", {1, 2, 4}, 2026122624ULL, bound_blocks,
      [](int d) { return lp::diagonal_pdmat(d); });
  pet::check_random<ld::mvpowerexp2_distrib<lp::factor_analytic_pdmat>>(
      "prec factor_analytic", {3}, 2026122625ULL, bound_blocks,
      [](int d) { return lp::factor_analytic_pdmat(d, 1); });
  pet::check_random<ld::mvpowerexp2_distrib<sut::matrix_log>>(
      "prec matrix_log", {2, 3}, 2026122626ULL, bound_blocks,
      [](int d) { return sut::matrix_log(d); });
}
