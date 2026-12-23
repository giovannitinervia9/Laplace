// Censored law of a unit-truncated one for negbin2, log-likelihood and derivatives to order 6
// against mpmath references (tests/data/reference/distrib_censored.csv). One set of laws per file: nvcc takes minutes on each.
#include <laplace/distrib/censored.hpp>
#include <laplace/distrib/negbin2.hpp>
#include <laplace/distrib/unit_truncated.hpp>

#include "censored_reference.hpp"

#include <doctest/doctest.h>

namespace ld = laplace::distrib;

TEST_CASE("censored of unit_truncated: negbin2 against mpmath") {
  const double bound_cens_ut[7] = {7, 40, 40, 45, 150, 950, 300};
  censored_reference_case<ld::censored_distrib<ld::unit_truncated_distrib<ld::negbin2_distrib>>, ld::negbin2_distrib>(
      "censored<unit_truncated<negbin2>>", "negbin2", 1, bound_cens_ut);
}
