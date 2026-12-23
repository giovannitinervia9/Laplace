// Censored law of a unit-truncated one for poisson, log-likelihood and derivatives to order 6
// against mpmath references (tests/data/reference/distrib_censored.csv). One set of laws per file: nvcc takes minutes on each.
#include <laplace/distrib/censored.hpp>
#include <laplace/distrib/poisson.hpp>
#include <laplace/distrib/unit_truncated.hpp>

#include "censored_reference.hpp"

#include <doctest/doctest.h>

namespace ld = laplace::distrib;

TEST_CASE("censored of unit_truncated: poisson against mpmath") {
  const double bound_cens_ut[7] = {10, 200, 200, 200, 200, 550, 350};
  censored_reference_case<ld::censored_distrib<ld::unit_truncated_distrib<ld::poisson_distrib>>, ld::poisson_distrib>(
      "censored<unit_truncated<poisson>>", "poisson", 1, bound_cens_ut);
}
