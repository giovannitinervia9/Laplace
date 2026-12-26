// Fourth and fifth directional derivatives along weighted triples of directions
// for mvpowerexp1_distrib and mvpowerexp2_distrib over log-Cholesky.
#include "mv_unit_triples_common.hpp"

#include <laplace/distrib/mvpowerexp1.hpp>
#include <laplace/distrib/mvpowerexp2.hpp>

namespace {

using PowerExpCov = laplace::distrib::mvpowerexp1_distrib<mv_unit_triples_test::log_chol>;
using PowerExpPrec = laplace::distrib::mvpowerexp2_distrib<mv_unit_triples_test::log_chol>;

constexpr double bound_cov_d4 = 100.0;
constexpr double bound_cov_d5 = 190.0;
constexpr double bound_prec_d4 = 6.0;
constexpr double bound_prec_d5 = 11.0;

}  // namespace

TEST_CASE("mv_unit_triples powerexp cov: against mpmath") {
  mv_unit_triples_test::run_triples_check<PowerExpCov>(
      "powerexp", "cov", "powerexp_cov", bound_cov_d4, bound_cov_d5,
      [](int d, int) { return PowerExpCov{mv_unit_triples_test::log_chol(d)}; },
      "/mv_unit_powerexp_triples.csv");
}

TEST_CASE("mv_unit_triples powerexp prec: against mpmath") {
  mv_unit_triples_test::run_triples_check<PowerExpPrec>(
      "powerexp", "prec", "powerexp_prec", bound_prec_d4, bound_prec_d5,
      [](int d, int) { return PowerExpPrec{mv_unit_triples_test::log_chol(d)}; },
      "/mv_unit_powerexp_triples.csv");
}
