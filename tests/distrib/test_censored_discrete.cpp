// Censored and unit-truncated log-likelihood and derivatives to order 6 for discrete laws
// (poisson, negbin2) against mpmath references (tests/data/reference/distrib_censored.csv).
#include <laplace/distrib/censored.hpp>
#include <laplace/distrib/negbin2.hpp>
#include <laplace/distrib/poisson.hpp>
#include <laplace/distrib/unit_truncated.hpp>

#include "censored_reference.hpp"

#include <doctest/doctest.h>

namespace ld = laplace::distrib;

TEST_CASE("censored and unit_truncated: poisson against mpmath") {
  const double bound_cens[7] = {10, 200, 200, 200, 200, 250, 200};
  const double bound_cens_ut[7] = {10, 200, 200, 200, 200, 400, 350};
  const double bound_ut[7] = {9, 10, 4, 20, 25, 60, 45};
  censored_reference_case<ld::censored_distrib<ld::poisson_distrib>, ld::poisson_distrib>(
      "censored<poisson>", "poisson", 0, bound_cens);
  censored_reference_case<ld::censored_distrib<ld::unit_truncated_distrib<ld::poisson_distrib>>, ld::poisson_distrib>(
      "censored<unit_truncated<poisson>>", "poisson", 1, bound_cens_ut);
  censored_reference_case<ld::unit_truncated_distrib<ld::poisson_distrib>, ld::poisson_distrib>(
      "unit_truncated<poisson>", "poisson", 2, bound_ut);
}

TEST_CASE("censored and unit_truncated: negbin2 against mpmath") {
  const double bound_cens[7] = {7, 25, 40, 45, 150, 950, 250};
  const double bound_cens_ut[7] = {7, 40, 40, 45, 150, 950, 300};
  const double bound_ut[7] = {4, 7, 20, 9, 25, 55, 90};
  censored_reference_case<ld::censored_distrib<ld::negbin2_distrib>, ld::negbin2_distrib>(
      "censored<negbin2>", "negbin2", 0, bound_cens);
  censored_reference_case<ld::censored_distrib<ld::unit_truncated_distrib<ld::negbin2_distrib>>, ld::negbin2_distrib>(
      "censored<unit_truncated<negbin2>>", "negbin2", 1, bound_cens_ut);
  censored_reference_case<ld::unit_truncated_distrib<ld::negbin2_distrib>, ld::negbin2_distrib>(
      "unit_truncated<negbin2>", "negbin2", 2, bound_ut);
}
