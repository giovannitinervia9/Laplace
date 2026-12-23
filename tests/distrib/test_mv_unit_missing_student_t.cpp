// Units with missing components: the multivariate Student t by covariance and by precision.
#include "mv_unit_missing_common.hpp"

namespace {
namespace mt = mv_unit_missing_test;
using Cov = laplace::distrib::mvstudent_t1_distrib<mv_unit_test::log_chol>;
using Prec = laplace::distrib::mvstudent_t2_distrib<mv_unit_test::log_chol>;

// About three times the errors measured on gcc, in units of 2^-52 of the largest entry of the output: value, d1, d2, c3, C, n.
constexpr double bound_cov[6] = {6, 6, 9, 18, 18, 27};
constexpr double bound_prec[6] = {6, 6, 9, 12, 9, 24};
constexpr double bound_direct_cov[6] = {6, 12, 6, 69, 27, 192};
constexpr double bound_direct_prec[6] = {6, 6, 9, 33, 18, 21};
}  // namespace

TEST_CASE("mv_unit missing student_t: orders 0 to 4 against mpmath") {
  mt::check_kernel<Cov>("/mv_unit_missing.csv", "student_t", "cov", "student_t cov", false, bound_cov);
  mt::check_kernel<Prec>("/mv_unit_missing.csv", "student_t", "prec", "student_t prec", false, bound_prec);
}

TEST_CASE("mv_unit missing student_t: complete responses through the kernel of the observed components") {
  mt::check_kernel<Cov>("/mv_unit.csv", "student_t", "cov", "student_t cov, complete", true, bound_direct_cov);
  mt::check_kernel<Prec>("/mv_unit.csv", "student_t", "prec", "student_t prec, complete", true, bound_direct_prec);
}

TEST_CASE("mv_unit missing student_t: orders 4 and 5 along triples, with links, against mpmath") {
  mt::check_triples<Cov>("student", "cov", "student_t cov", 18, 21);
  mt::check_triples<Prec>("student", "prec", "student_t prec", 24, 105);
}

TEST_CASE("mv_unit missing student_t: no observed component") {
  mt::check_nothing_observed<Cov>(true);
  mt::check_nothing_observed<Prec>(true);
}

TEST_CASE("mv_unit missing student_t: expected information") {
  const mt::info_errors c = mt::expected_info_errors<Cov>(true, 14.0, 0.1);
  const mt::info_errors p = mt::expected_info_errors<Prec>(true, 14.0, 0.1);
  CHECK(std::fmax(c.complete, p.complete) <= 4);
  CHECK(std::fmax(c.integral, p.integral) <= 2.4e-14);
}
