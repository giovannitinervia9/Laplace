// Censored and unit-truncated laws for poisson, log-likelihood and derivatives to order 6
// against mpmath references (tests/data/reference/distrib_censored.csv). One set of laws per file: nvcc takes minutes on each.
#include <laplace/distrib/censored.hpp>
#include <laplace/distrib/poisson.hpp>
#include <laplace/distrib/unit_truncated.hpp>

#include "censored_reference.hpp"

#include <doctest/doctest.h>

namespace ld = laplace::distrib;

TEST_CASE("censored and unit_truncated: poisson against mpmath") {
  const double bound_cens[7] = {10, 200, 200, 200, 200, 550, 200};
  const double bound_ut[7] = {9, 17, 5, 20, 25, 60, 45};
  censored_reference_case<ld::censored_distrib<ld::poisson_distrib>, ld::poisson_distrib>(
      "censored<poisson>", "poisson", 0, bound_cens);
  censored_reference_case<ld::unit_truncated_distrib<ld::poisson_distrib>, ld::poisson_distrib>(
      "unit_truncated<poisson>", "poisson", 2, bound_ut);
}
