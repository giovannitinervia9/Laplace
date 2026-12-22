// Censored and unit-truncated log-likelihood and derivatives to order 6 for continuous laws
// (gaussian1, gamma1) against mpmath references (tests/data/reference/distrib_censored.csv).
#include <laplace/distrib/censored.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/unit_truncated.hpp>

#include "censored_reference.hpp"

#include <doctest/doctest.h>

namespace ld = laplace::distrib;

TEST_CASE("censored and unit_truncated: gaussian1 against mpmath") {
  const double bound_cens[7] = {4, 300, 300, 300, 300, 300, 300};
  const double bound_cens_ut[7] = {4, 450, 450, 450, 450, 450, 450};
  const double bound_ut[7] = {4, 4, 4, 5, 4, 15, 4};
  censored_reference_case<ld::censored_distrib<ld::gaussian1_distrib>, ld::gaussian1_distrib>(
      "censored<gaussian1>", "gaussian1", 0, bound_cens);
  censored_reference_case<ld::censored_distrib<ld::unit_truncated_distrib<ld::gaussian1_distrib>>,
                          ld::gaussian1_distrib>("censored<unit_truncated<gaussian1>>", "gaussian1", 1, bound_cens_ut);
  censored_reference_case<ld::unit_truncated_distrib<ld::gaussian1_distrib>, ld::gaussian1_distrib>(
      "unit_truncated<gaussian1>", "gaussian1", 2, bound_ut);
}

TEST_CASE("censored and unit_truncated: gamma1 against mpmath") {
  const double bound_cens[7] = {10, 100, 90, 45, 75, 600, 450};
  const double bound_cens_ut[7] = {20, 150, 150, 90, 150, 350, 750};
  const double bound_ut[7] = {7, 25, 20, 35, 60, 95, 150};
  censored_reference_case<ld::censored_distrib<ld::gamma1_distrib>, ld::gamma1_distrib>(
      "censored<gamma1>", "gamma1", 0, bound_cens);
  censored_reference_case<ld::censored_distrib<ld::unit_truncated_distrib<ld::gamma1_distrib>>, ld::gamma1_distrib>(
      "censored<unit_truncated<gamma1>>", "gamma1", 1, bound_cens_ut);
  censored_reference_case<ld::unit_truncated_distrib<ld::gamma1_distrib>, ld::gamma1_distrib>(
      "unit_truncated<gamma1>", "gamma1", 2, bound_ut);
}
