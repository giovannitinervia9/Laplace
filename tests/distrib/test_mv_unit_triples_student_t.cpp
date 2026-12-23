// Fourth and fifth directional derivatives along weighted triples of directions
// for mvstudent_t1_distrib and mvstudent_t2_distrib over log-Cholesky.
#include "mv_unit_triples_common.hpp"

namespace {

using StudCov = laplace::distrib::mvstudent_t1_distrib<mv_unit_triples_test::log_chol>;
using StudPrec = laplace::distrib::mvstudent_t2_distrib<mv_unit_triples_test::log_chol>;

constexpr double bound_cov_d4 = 110.0;
constexpr double bound_cov_d5 = 750.0;
constexpr double bound_prec_d4 = 40.0;
constexpr double bound_prec_d5 = 85.0;

}  // namespace

TEST_CASE("mv_unit_triples student_t cov: against mpmath") {
  mv_unit_triples_test::run_triples_check<StudCov>(
      "student", "cov", "student_cov", bound_cov_d4, bound_cov_d5,
      [](int d, int) { return StudCov{mv_unit_triples_test::log_chol(d)}; });
}

TEST_CASE("mv_unit_triples student_t prec: against mpmath") {
  mv_unit_triples_test::run_triples_check<StudPrec>(
      "student", "prec", "student_prec", bound_prec_d4, bound_prec_d5,
      [](int d, int) { return StudPrec{mv_unit_triples_test::log_chol(d)}; });
}
