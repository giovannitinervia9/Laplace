// Reference checks for the unit kernel of the Student t copula: ar1 correlation, and the precision form.
#include "copula_unit_common.hpp"

#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/student_t1.hpp>
#include <laplace/pdmat/ar1.hpp>
#include <laplace/pdmat/unit_diagonal_inverse.hpp>

namespace {

namespace ld = laplace::distrib;
namespace lp = laplace::pdmat;

constexpr const char* file = "distrib_student_copula.csv";
using inverse_ar1 = lp::unit_diagonal_inverse_pdmat<lp::ar1_pdmat>;
using precision_law = ld::elliptical_copula_distrib<ld::mvstudent_t2_distrib<inverse_ar1>, ld::gamma1_distrib,
                                                    ld::student_t1_distrib, ld::gaussian1_distrib>;

// Units of 2^-52 of the largest entry of the output: value, d1, d2, c3, C, n.
constexpr double bound_ar1[6] = {13, 370, 24, 49, 38, 210};
constexpr double bound_precision[6] = {2, 5, 5, 110, 33, 530};
// far scores: terms of size (|d log|z| / d nu|)^k cancel at order k
constexpr double bound_extreme[6] = {3, 5, 4400, 1.6e7, 9.1e6, 9.2e10};

}  // namespace

TEST_CASE("Student copula unit: gamma, gamma and Student t components, ar1") {
  using Copula = ld::elliptical_copula_distrib<ld::mvstudent_t1_distrib<lp::ar1_pdmat>, ld::gamma1_distrib,
                                               ld::student_t1_distrib>;
  copula_unit_test::check_copula_cases(Copula(lp::ar1_pdmat(3), {0, 0, 1}), "t_gamma_gamma_student_ar1", "cov",
                                       bound_ar1, file);
}

TEST_CASE("Student copula unit precision: gamma, Student t and Gaussian components") {
  copula_unit_test::check_copula_cases(precision_law(inverse_ar1(lp::ar1_pdmat(3)), {0, 1, 2}),
                                       "t_gamma_student_gauss_uinv", "prec", bound_precision, file);
}

TEST_CASE("Student copula unit precision: scores beyond the double range, nu = 1/2") {
  copula_unit_test::check_copula_cases(precision_law(inverse_ar1(lp::ar1_pdmat(3)), {0, 1, 2}),
                                       "t_gamma_student_gauss_extreme", "prec", bound_extreme, file);
}
