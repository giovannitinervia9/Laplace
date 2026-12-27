// Reference checks for the covariance-form Gaussian copula unit kernel.
#include "copula_unit_instances.hpp"

#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/student_t1.hpp>
#include <laplace/distrib/weibull.hpp>
#include <laplace/pdmat/ar1.hpp>
#include <laplace/pdmat/matrix_log_corr.hpp>
#include <laplace/pdmat/unstructured.hpp>

namespace {

namespace ld = laplace::distrib;
namespace lp = laplace::pdmat;

// Three times the errors measured on gcc, at least 4, in units of 2^-52 of the largest entry of the output:
// value, d1, d2, c3, C, n.
constexpr double bound_cov[6] = {6, 71, 14, 25, 20, 70};
// The derivatives of the logarithm of a correlation matrix are longer and lose more.
constexpr double bound_matrix_log[6] = {33, 210, 260, 1210, 122, 940};

}  // namespace

TEST_CASE("copula unit covariance: gauss_gamma_corr") {
  using Copula = ld::elliptical_copula_distrib<ld::mvgaussian1_distrib<lp::unstructured_corr_pdmat>,
                                               ld::gaussian1_distrib, ld::gamma1_distrib>;
  const Copula law(lp::unstructured_corr_pdmat(2), {0, 1});
  copula_unit_test::check_copula_cases(law, "gauss_gamma_corr", "cov", bound_cov);
}

TEST_CASE("copula unit covariance: weibull_student_gamma_corr") {
  using Copula = ld::elliptical_copula_distrib<ld::mvgaussian1_distrib<lp::unstructured_corr_pdmat>,
                                               ld::weibull_distrib, ld::student_t1_distrib, ld::gamma1_distrib>;
  const Copula law(lp::unstructured_corr_pdmat(3), {0, 1, 2});
  copula_unit_test::check_copula_cases(law, "weibull_student_gamma_corr", "cov", bound_cov);
}

TEST_CASE("copula unit covariance: gamma_gamma_student_ar1") {
  using Copula = ld::elliptical_copula_distrib<ld::mvgaussian1_distrib<lp::ar1_pdmat>, ld::gamma1_distrib,
                                               ld::student_t1_distrib>;
  const Copula law(lp::ar1_pdmat(3), {0, 0, 1});
  copula_unit_test::check_copula_cases(law, "gamma_gamma_student_ar1", "cov", bound_cov);
}

TEST_CASE("copula unit covariance: gauss_gamma_mlog") {
  using Copula = ld::elliptical_copula_distrib<ld::mvgaussian1_distrib<lp::matrix_log_corr_pdmat>,
                                               ld::gaussian1_distrib, ld::gamma1_distrib>;
  const Copula law(lp::matrix_log_corr_pdmat(3), {0, 1, 0});
  copula_unit_test::check_copula_cases(law, "gauss_gamma_mlog", "cov", bound_matrix_log);
}
