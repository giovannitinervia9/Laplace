// Unit kernels of mvstudent_t1 and mvstudent_t2 over structures mapped to log-Cholesky coordinates,
// against mpmath and against the block kernel.
#include "structured_unit_common.hpp"

#include <type_traits>

namespace {

namespace ld = laplace::distrib;
namespace lp = laplace::pdmat;
namespace sut = structured_unit_test;

template <class Law>
inline constexpr bool uses_blocks = std::is_base_of_v<ld::mv_unit_block_kernel<Law>, ld::mv_unit_kernel<Law>>;
static_assert(!uses_blocks<ld::mvstudent_t1_distrib<lp::diagonal_pdmat>>);
static_assert(uses_blocks<ld::mvstudent_t1_distrib<lp::ar1_pdmat>>);
static_assert(uses_blocks<ld::mvgaussian1_distrib<lp::diagonal_pdmat>>);

// Three times the errors measured on gcc, at least 4, in units of 2^-52 of the largest entry of the
// output: value, d1, d2, c3, C, n. n is a sum of terms of both signs, which can cancel.
constexpr double bound_mpmath[6] = {4, 8, 12, 46, 33, 63};
constexpr double bound_mpmath_blocks[6] = {4, 4, 5, 16, 11, 65};
constexpr double bound_blocks[6] = {7, 20, 44, 72, 96, 3210};

}  // namespace

TEST_CASE("mv_unit structured mvstudent_t1: against mpmath") {
  sut::check_mpmath<ld::mvstudent_t1_distrib<lp::diagonal_pdmat>>(
      "student_t", "cov_diagonal", "cov diagonal", bound_mpmath, bound_mpmath_blocks,
      [](int d) { return lp::diagonal_pdmat(d); });
  sut::check_mpmath<ld::mvstudent_t1_distrib<lp::factor_analytic_pdmat>>(
      "student_t", "cov_factor_analytic", "cov factor_analytic", bound_mpmath, bound_mpmath_blocks,
      [](int d) { return lp::factor_analytic_pdmat(d, 1); });
  sut::check_mpmath<ld::mvstudent_t1_distrib<sut::matrix_log>>(
      "student_t", "cov_matrix_log", "cov matrix_log", bound_mpmath, bound_mpmath_blocks,
      [](int d) { return sut::matrix_log(d); });
}

TEST_CASE("mv_unit structured mvstudent_t1: against the blocks") {
  sut::check_blocks<ld::mvstudent_t1_distrib<lp::diagonal_pdmat>>(
      "cov diagonal", {1, 2, 4}, true, 2026122318ULL, bound_blocks,
      [](int d) { return lp::diagonal_pdmat(d); });
  sut::check_blocks<ld::mvstudent_t1_distrib<lp::factor_analytic_pdmat>>(
      "cov factor_analytic", {3}, true, 2026122319ULL, bound_blocks,
      [](int d) { return lp::factor_analytic_pdmat(d, 1); });
  sut::check_blocks<ld::mvstudent_t1_distrib<sut::matrix_log>>(
      "cov matrix_log", {2, 3}, true, 2026122320ULL, bound_blocks,
      [](int d) { return sut::matrix_log(d); });
}

TEST_CASE("mv_unit structured mvstudent_t2: against mpmath") {
  sut::check_mpmath<ld::mvstudent_t2_distrib<lp::diagonal_pdmat>>(
      "student_t", "prec_diagonal", "prec diagonal", bound_mpmath, bound_mpmath_blocks,
      [](int d) { return lp::diagonal_pdmat(d); });
  sut::check_mpmath<ld::mvstudent_t2_distrib<lp::factor_analytic_pdmat>>(
      "student_t", "prec_factor_analytic", "prec factor_analytic", bound_mpmath, bound_mpmath_blocks,
      [](int d) { return lp::factor_analytic_pdmat(d, 1); });
  sut::check_mpmath<ld::mvstudent_t2_distrib<sut::matrix_log>>(
      "student_t", "prec_matrix_log", "prec matrix_log", bound_mpmath, bound_mpmath_blocks,
      [](int d) { return sut::matrix_log(d); });
}

TEST_CASE("mv_unit structured mvstudent_t2: against the blocks") {
  sut::check_blocks<ld::mvstudent_t2_distrib<lp::diagonal_pdmat>>(
      "prec diagonal", {1, 2, 4}, true, 2026122322ULL, bound_blocks,
      [](int d) { return lp::diagonal_pdmat(d); });
  sut::check_blocks<ld::mvstudent_t2_distrib<lp::factor_analytic_pdmat>>(
      "prec factor_analytic", {3}, true, 2026122323ULL, bound_blocks,
      [](int d) { return lp::factor_analytic_pdmat(d, 1); });
  sut::check_blocks<ld::mvstudent_t2_distrib<sut::matrix_log>>(
      "prec matrix_log", {2, 3}, true, 2026122324ULL, bound_blocks,
      [](int d) { return sut::matrix_log(d); });
}
