// Censored and unit-truncated laws for gaussian1, log-likelihood and derivatives to order 6
// against mpmath references (tests/data/reference/distrib_censored.csv). One set of laws per file: nvcc takes minutes on each.
#include <laplace/distrib/censored.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/unit_truncated.hpp>

#include "censored_reference.hpp"

#include <doctest/doctest.h>

namespace ld = laplace::distrib;

LAPLACE_TEST_CENSORED_WINDOW(, ld::gaussian1_distrib)  // for test_censored_truncated_gaussian1.cpp too

TEST_CASE("censored and unit_truncated: gaussian1 against mpmath") {
  const double bound_cens[7] = {4, 300, 300, 300, 300, 300, 300};
  const double bound_ut[7] = {4, 4, 4, 5, 4, 15, 7};
  censored_reference_case<ld::censored_distrib<ld::gaussian1_distrib>, ld::gaussian1_distrib>(
      "censored<gaussian1>", "gaussian1", 0, bound_cens);
  censored_reference_case<ld::unit_truncated_distrib<ld::gaussian1_distrib>, ld::gaussian1_distrib>(
      "unit_truncated<gaussian1>", "gaussian1", 2, bound_ut);
}
