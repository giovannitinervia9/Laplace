// Censored and unit-truncated laws for gamma1, log-likelihood and derivatives to order 6
// against mpmath references (tests/data/reference/distrib_censored.csv). One set of laws per file: nvcc takes minutes on each.
#include <laplace/distrib/censored.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/unit_truncated.hpp>

#include "censored_reference.hpp"

#include <doctest/doctest.h>

namespace ld = laplace::distrib;

LAPLACE_TEST_CENSORED_WINDOW(, ld::gamma1_distrib)  // for test_censored_truncated_gamma1.cpp too

TEST_CASE("censored and unit_truncated: gamma1 against mpmath") {
  const double bound_cens[7] = {10, 100, 90, 60, 130, 600, 500};
  const double bound_ut[7] = {7, 25, 20, 35, 60, 95, 150};
  censored_reference_case<ld::censored_distrib<ld::gamma1_distrib>, ld::gamma1_distrib>(
      "censored<gamma1>", "gamma1", 0, bound_cens);
  censored_reference_case<ld::unit_truncated_distrib<ld::gamma1_distrib>, ld::gamma1_distrib>(
      "unit_truncated<gamma1>", "gamma1", 2, bound_ut);
}
