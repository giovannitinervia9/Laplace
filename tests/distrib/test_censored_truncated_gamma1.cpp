// Censored law of a unit-truncated one for gamma1, log-likelihood and derivatives to order 6
// against mpmath references (tests/data/reference/distrib_censored.csv). One set of laws per file: nvcc takes minutes on each.
#include <laplace/distrib/censored.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/unit_truncated.hpp>

#include "censored_reference.hpp"

#include <doctest/doctest.h>

namespace ld = laplace::distrib;

TEST_CASE("censored of unit_truncated: gamma1 against mpmath") {
  const double bound_cens_ut[7] = {20, 150, 150, 90, 150, 350, 750};
  censored_reference_case<ld::censored_distrib<ld::unit_truncated_distrib<ld::gamma1_distrib>>, ld::gamma1_distrib>(
      "censored<unit_truncated<gamma1>>", "gamma1", 1, bound_cens_ut);
}
