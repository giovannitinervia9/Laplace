// Unit kernels of mvgaussian1, mvgaussian2, mvstudent_t1 and mvstudent_t2 over
// one-factor factor_analytic_pdmat at vanishing specific variances, against mpmath.
#include "structured_unit_common.hpp"

namespace {

namespace ld = laplace::distrib;
namespace lp = laplace::pdmat;

constexpr double bound_gauss_cov_one[6] = {3, 6, 7, 6, 6, 20};
constexpr double bound_gauss_cov_two[6] = {3, 3, 4, 4, 6, 30};
constexpr double bound_gauss_prec_one[6] = {3, 4, 8, 15, 16, 20};
constexpr double bound_gauss_prec_two[6] = {3, 4, 6, 12, 8, 85};
constexpr double bound_student_cov_one[6] = {3, 4, 18, 40, 50, 50};
// more vanishing variances than factors, residuals not drawn from the law: the kernel, which factorizes the matrix, keeps its value only
constexpr double bound_student_cov_two[6] = {3, 1e300, 1e300, 1e300, 1e300, 1e300};
constexpr double bound_student_cov_two_blocks[6] = {3, 3, 9, 5, 12, 85};
constexpr double bound_student_prec_one[6] = {3, 7, 35, 240, 150, 400};
constexpr double bound_student_prec_two[6] = {3, 1e300, 1e300, 1e300, 1e300, 1e300};
constexpr double bound_student_prec_two_blocks[6] = {3, 4, 4, 12, 5, 25};

}  // namespace

TEST_CASE("mv_unit structured mvgaussian1 vanishing: against mpmath") {
  using Law = ld::mvgaussian1_distrib<lp::factor_analytic_pdmat>;
  auto make_law = [](int d, const std::vector<double>&) { return Law{lp::factor_analytic_pdmat(d, 1)}; };
  mv_unit_test::run_mpmath_check<Law>("structured_unit_vanishing.csv", "gaussian", "cov_factor_analytic_one",
                                      "cov fa_one", bound_gauss_cov_one, bound_gauss_cov_one, make_law);
  mv_unit_test::run_mpmath_check<Law>("structured_unit_vanishing.csv", "gaussian", "cov_factor_analytic_two",
                                      "cov fa_two", bound_gauss_cov_two, bound_gauss_cov_two, make_law);
}

TEST_CASE("mv_unit structured mvgaussian2 vanishing: against mpmath") {
  using Law = ld::mvgaussian2_distrib<lp::factor_analytic_pdmat>;
  auto make_law = [](int d, const std::vector<double>&) { return Law{lp::factor_analytic_pdmat(d, 1)}; };
  mv_unit_test::run_mpmath_check<Law>("structured_unit_vanishing.csv", "gaussian", "prec_factor_analytic_one",
                                      "prec fa_one", bound_gauss_prec_one, bound_gauss_prec_one, make_law);
  mv_unit_test::run_mpmath_check<Law>("structured_unit_vanishing.csv", "gaussian", "prec_factor_analytic_two",
                                      "prec fa_two", bound_gauss_prec_two, bound_gauss_prec_two, make_law);
}

TEST_CASE("mv_unit structured mvstudent_t1 vanishing: against mpmath") {
  using Law = ld::mvstudent_t1_distrib<lp::factor_analytic_pdmat>;
  auto make_law = [](int d, const std::vector<double>&) { return Law{lp::factor_analytic_pdmat(d, 1)}; };
  mv_unit_test::run_mpmath_check<Law>("structured_unit_vanishing.csv", "student_t", "cov_factor_analytic_one",
                                      "cov fa_one", bound_student_cov_one, bound_student_cov_one, make_law);
  mv_unit_test::run_mpmath_check<Law>("structured_unit_vanishing.csv", "student_t", "cov_factor_analytic_two",
                                      "cov fa_two", bound_student_cov_two,
                                      bound_student_cov_two_blocks, make_law);
}

TEST_CASE("mv_unit structured mvstudent_t2 vanishing: against mpmath") {
  using Law = ld::mvstudent_t2_distrib<lp::factor_analytic_pdmat>;
  auto make_law = [](int d, const std::vector<double>&) { return Law{lp::factor_analytic_pdmat(d, 1)}; };
  mv_unit_test::run_mpmath_check<Law>("structured_unit_vanishing.csv", "student_t", "prec_factor_analytic_one",
                                      "prec fa_one", bound_student_prec_one, bound_student_prec_one, make_law);
  mv_unit_test::run_mpmath_check<Law>("structured_unit_vanishing.csv", "student_t", "prec_factor_analytic_two",
                                      "prec fa_two", bound_student_prec_two,
                                      bound_student_prec_two_blocks, make_law);
}
