// Fourth and fifth directional derivatives along weighted triples of directions
// for mvgaussian1_distrib and mvgaussian2_distrib over log-Cholesky.
#include "mv_unit_triples_common.hpp"

#include <laplace/pdmat/ar1.hpp>

namespace {

using GaussCov = laplace::distrib::mvgaussian1_distrib<mv_unit_triples_test::log_chol>;
using GaussPrec = laplace::distrib::mvgaussian2_distrib<mv_unit_triples_test::log_chol>;
using StudCov = laplace::distrib::mvstudent_t1_distrib<mv_unit_triples_test::log_chol>;
using StudPrec = laplace::distrib::mvstudent_t2_distrib<mv_unit_triples_test::log_chol>;

static_assert(laplace::distrib::mv_unit_has_triples<GaussCov>);
static_assert(laplace::distrib::mv_unit_has_triples<GaussPrec>);
static_assert(laplace::distrib::mv_unit_has_triples<StudCov>);
static_assert(laplace::distrib::mv_unit_has_triples<StudPrec>);
static_assert(laplace::distrib::mv_unit_has_triples<laplace::distrib::multinomial_distrib>);
static_assert(laplace::distrib::mv_unit_has_triples<laplace::distrib::dirichlet_distrib>);
static_assert(!laplace::distrib::mv_unit_has_triples<laplace::distrib::mvgaussian1_distrib<laplace::pdmat::ar1_pdmat>>);

constexpr double bound_cov_d4 = 17.0;
constexpr double bound_cov_d5 = 40.0;
constexpr double bound_prec_d4 = 7.0;
constexpr double bound_prec_d5 = 7.0;

}  // namespace

TEST_CASE("mv_unit_triples gaussian cov: against mpmath") {
  mv_unit_triples_test::run_triples_check<GaussCov>(
      "gaussian", "cov", "gaussian_cov", bound_cov_d4, bound_cov_d5,
      [](int d, int) { return GaussCov{mv_unit_triples_test::log_chol(d)}; });
}

TEST_CASE("mv_unit_triples gaussian prec: against mpmath") {
  mv_unit_triples_test::run_triples_check<GaussPrec>(
      "gaussian", "prec", "gaussian_prec", bound_prec_d4, bound_prec_d5,
      [](int d, int) { return GaussPrec{mv_unit_triples_test::log_chol(d)}; });
}
