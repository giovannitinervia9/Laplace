// Censored law of a unit-truncated one for gaussian1, log-likelihood and derivatives to order 6
// against mpmath references (tests/data/reference/distrib_censored.csv). One set of laws per file: nvcc takes minutes on each.
#include <laplace/distrib/censored.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/unit_truncated.hpp>

#include "censored_reference.hpp"

#include <doctest/doctest.h>

namespace ld = laplace::distrib;

TEST_CASE("censored of unit_truncated: gaussian1 against mpmath") {
  const double bound_cens_ut[7] = {4, 450, 450, 450, 450, 450, 450};
  censored_reference_case<ld::censored_distrib<ld::unit_truncated_distrib<ld::gaussian1_distrib>>, ld::gaussian1_distrib>(
      "censored<unit_truncated<gaussian1>>", "gaussian1", 1, bound_cens_ut);
}
