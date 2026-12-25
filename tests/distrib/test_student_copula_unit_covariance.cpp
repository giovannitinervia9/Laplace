// Reference checks for the unit kernel of the Student t copula, correlation-matrix form.
#include "copula_unit_common.hpp"

#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/student_t1.hpp>
#include <laplace/distrib/weibull.hpp>
#include <laplace/pdmat/unstructured.hpp>

namespace {

namespace ld = laplace::distrib;
namespace lp = laplace::pdmat;

constexpr const char* file = "distrib_student_copula.csv";
using corr = lp::unstructured_corr_pdmat;
using gauss_gamma = ld::elliptical_copula_distrib<ld::mvstudent_t1_distrib<corr>, ld::gaussian1_distrib,
                                                  ld::gamma1_distrib>;

// Units of 2^-52 of the largest entry of the output: value, d1, d2, c3, C, n.
constexpr double bound_two[6] = {9, 35, 4, 11, 10, 150};
constexpr double bound_three[6] = {4, 90, 13, 26, 56, 440};
// far scores: terms of size (|d log|z| / d nu|)^k cancel at order k
constexpr double bound_extreme[6] = {4, 8500, 4400, 1.4e7, 7.1e6, 1.8e10};
constexpr double bound_large_nu[6] = {4, 6, 8, 9, 7, 7};

}  // namespace

TEST_CASE("Student copula unit covariance: Gaussian and gamma components") {
  copula_unit_test::check_copula_cases(gauss_gamma(corr(2), {0, 1}), "t_gauss_gamma_corr", "cov", bound_two, file);
}

TEST_CASE("Student copula unit covariance: scores beyond the double range, nu = 1/2") {
  copula_unit_test::check_copula_cases(gauss_gamma(corr(2), {0, 1}), "t_gauss_gamma_extreme", "cov", bound_extreme,
                                       file);
}

TEST_CASE("Student copula unit covariance: nu = 1e6") {
  copula_unit_test::check_copula_cases(gauss_gamma(corr(2), {0, 1}), "t_gauss_gamma_large_nu", "cov", bound_large_nu,
                                       file);
}

TEST_CASE("Student copula unit covariance: Weibull, Student t and gamma components") {
  using Copula = ld::elliptical_copula_distrib<ld::mvstudent_t1_distrib<corr>, ld::weibull_distrib,
                                               ld::student_t1_distrib, ld::gamma1_distrib>;
  copula_unit_test::check_copula_cases(Copula(corr(3), {0, 1, 2}), "t_weibull_student_gamma_corr", "cov", bound_three,
                                       file);
}
