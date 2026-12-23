// Units with missing components: the multivariate Gaussian by covariance and by precision.
#include "mv_unit_missing_common.hpp"

namespace {
namespace mt = mv_unit_missing_test;
using Cov = laplace::distrib::mvgaussian1_distrib<mv_unit_test::log_chol>;
using Prec = laplace::distrib::mvgaussian2_distrib<mv_unit_test::log_chol>;

// About three times the errors measured on gcc, in units of 2^-52 of the largest entry of the output: value, d1, d2, c3, C, n.
constexpr double bound_cov[6] = {6, 6, 9, 6, 12, 27};
constexpr double bound_prec[6] = {6, 6, 6, 6, 6, 9};
constexpr double bound_direct_cov[6] = {6, 12, 9, 12, 9, 15};
constexpr double bound_direct_prec[6] = {6, 6, 6, 6, 6, 6};
}  // namespace

TEST_CASE("mv_unit missing gaussian: orders 0 to 4 against mpmath") {
  mt::check_kernel<Cov>("/mv_unit_missing.csv", "gaussian", "cov", "gaussian cov", false, bound_cov);
  mt::check_kernel<Prec>("/mv_unit_missing.csv", "gaussian", "prec", "gaussian prec", false, bound_prec);
}

TEST_CASE("mv_unit missing gaussian: complete responses through the kernel of the observed components") {
  mt::check_kernel<Cov>("/mv_unit.csv", "gaussian", "cov", "gaussian cov, complete", true, bound_direct_cov);
  mt::check_kernel<Prec>("/mv_unit.csv", "gaussian", "prec", "gaussian prec, complete", true, bound_direct_prec);
}

TEST_CASE("mv_unit missing gaussian: orders 4 and 5 along triples, with links, against mpmath") {
  mt::check_triples<Cov>("gaussian", "cov", "gaussian cov", 66, 21);
  mt::check_triples<Prec>("gaussian", "prec", "gaussian prec", 6, 6);
}

TEST_CASE("mv_unit missing gaussian: no observed component") {
  mt::check_nothing_observed<Cov>(false);
  mt::check_nothing_observed<Prec>(false);
}

TEST_CASE("mv_unit missing gaussian: expected information") {
  const mt::info_errors c = mt::expected_info_errors<Cov>(false, 4.0, 0.05);
  const mt::info_errors p = mt::expected_info_errors<Prec>(false, 4.0, 0.05);
  CHECK(std::fmax(c.complete, p.complete) <= 4);
  CHECK(std::fmax(c.integral, p.integral) <= 1.5e-14);
}
