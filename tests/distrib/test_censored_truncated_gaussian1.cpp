// Censored law of a unit-truncated one for gaussian1, log-likelihood and derivatives to order 6
// against mpmath references (tests/data/reference/distrib_censored.csv). The kernel of the
// orders 4 to 6 is compiled in test_censored_truncated_gaussian1_orders46.cpp: nvcc takes minutes on each.
#include <laplace/distrib/censored.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/unit_truncated.hpp>

#include "censored_reference.hpp"

#include <doctest/doctest.h>

namespace ld = laplace::distrib;
using censored_ut_gaussian1 = ld::censored_distrib<ld::unit_truncated_distrib<ld::gaussian1_distrib>>;

LAPLACE_TEST_CENSORED_WINDOW(extern, ld::gaussian1_distrib)  // compiled in test_censored_gaussian1.cpp
LAPLACE_TEST_CENSORED_ORDERS(extern, censored_ut_gaussian1, ld::gaussian1_distrib, 4, 6)

TEST_CASE("censored of unit_truncated: gaussian1 against mpmath") {
  const double bound_cens_ut[7] = {4, 450, 450, 450, 450, 450, 450};
  censored_reference_case<censored_ut_gaussian1, ld::gaussian1_distrib, 3>(
      "censored<unit_truncated<gaussian1>>", "gaussian1", 1, bound_cens_ut);
}
