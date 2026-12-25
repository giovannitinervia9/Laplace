// Reference checks for the unit kernel of the Gaussian copula when some components of the response are missing.
#include "copula_unit_common.hpp"

#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/student_t1.hpp>
#include <laplace/distrib/weibull.hpp>
#include <laplace/pdmat/ar1.hpp>
#include <laplace/pdmat/unit_diagonal_inverse.hpp>
#include <laplace/pdmat/unstructured.hpp>

namespace {

namespace ld = laplace::distrib;
namespace lp = laplace::pdmat;

constexpr const char* file = "distrib_copula_missing.csv";
using corr = lp::unstructured_corr_pdmat;
using ar1_inverse = lp::unit_diagonal_inverse_pdmat<lp::ar1_pdmat>;
using cov_three = ld::elliptical_copula_distrib<ld::mvgaussian1_distrib<corr>, ld::weibull_distrib, ld::student_t1_distrib,
                                                ld::gamma1_distrib>;
using prec_three = ld::elliptical_copula_distrib<ld::mvgaussian2_distrib<ar1_inverse>, ld::gamma1_distrib,
                                                 ld::student_t1_distrib, ld::gaussian1_distrib>;

const cov_three cov_law(corr(3), {0, 1, 2});
const prec_three prec_law(ar1_inverse(lp::ar1_pdmat(3)), {0, 1, 2});

// Units of 2^-52 of the largest entry of the output: value, d1, d2, c3, C, n.
constexpr double bound_cov[6] = {4, 6, 7, 36, 10, 52};
constexpr double bound_prec[6] = {2, 6, 12, 15, 6, 36};
constexpr double bound_four[6] = {2, 6, 7, 9, 6, 27};

}  // namespace

static_assert(ld::mv_unit_admits_missing<cov_three> && ld::mv_unit_admits_missing<prec_three>);

TEST_CASE("copula unit missing: correlation matrix") {
  copula_unit_test::check_copula_cases(cov_law, "missing_corr", "cov", bound_cov, file, true);
}

TEST_CASE("copula unit missing: inverse of the correlation matrix") {
  copula_unit_test::check_copula_cases(prec_law, "missing_uinv", "prec", bound_prec, file, true);
}

TEST_CASE("copula unit missing: four components, the matrix by rows") {
  using Copula = ld::elliptical_copula_distrib<ld::mvgaussian1_distrib<corr>, ld::gaussian1_distrib, ld::gamma1_distrib>;
  copula_unit_test::check_copula_cases(Copula(corr(4), {0, 1, 0, 1}), "missing_four", "cov", bound_four, file, true);
}

TEST_CASE("copula unit missing: a complete response, and nothing observed") {
  const std::string path = std::string(LAPLACE_REFERENCE_DIR) + "/distrib_elliptical_copula.csv";
  const auto cov = mv_unit_test::read_cases(path, "weibull_student_gamma_corr", "cov");
  const auto prec = mv_unit_test::read_cases(path, "gamma_student_gauss_uinv", "prec");
  REQUIRE(!cov.empty());
  REQUIRE(!prec.empty());
  const double ec = copula_unit_test::largest_difference(ld::mv_unit_kernel<cov_three>(cov_law, true),
                                                         ld::mv_unit_kernel<cov_three>(cov_law), cov);
  const double ep = copula_unit_test::largest_difference(ld::mv_unit_kernel<prec_three>(prec_law, true),
                                                         ld::mv_unit_kernel<prec_three>(prec_law), prec);
  MESSAGE("a complete response with and without the reading of a NaN: ", ec, " and ", ep);
  CHECK(ec <= 4.0);
  CHECK(ep <= 4.0);
  copula_unit_test::check_nothing_observed(cov_law, cov);
  copula_unit_test::check_nothing_observed(prec_law, prec);
}
