// Censored law of a unit-truncated one for gamma1, log-likelihood and derivatives to order 6
// against mpmath references (tests/data/reference/distrib_censored.csv). The kernels of the
// orders 2 to 6 are compiled in test_censored_truncated_gamma1_order2.cpp, _orders34.cpp, _order5.cpp and
// _order6.cpp, that of log P(W) in test_censored_gamma1.cpp: nvcc takes minutes on each.
#include <laplace/distrib/censored.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/unit_truncated.hpp>

#include "censored_reference.hpp"

#include <doctest/doctest.h>

namespace ld = laplace::distrib;
using censored_ut_gamma1 = ld::censored_distrib<ld::unit_truncated_distrib<ld::gamma1_distrib>>;

LAPLACE_TEST_CENSORED_WINDOW(extern, ld::gamma1_distrib)
LAPLACE_TEST_CENSORED_ORDERS(extern, censored_ut_gamma1, ld::gamma1_distrib, 2, 2)
LAPLACE_TEST_CENSORED_ORDERS(extern, censored_ut_gamma1, ld::gamma1_distrib, 3, 4)
LAPLACE_TEST_CENSORED_ORDERS(extern, censored_ut_gamma1, ld::gamma1_distrib, 5, 5)
LAPLACE_TEST_CENSORED_ORDERS(extern, censored_ut_gamma1, ld::gamma1_distrib, 6, 6)

TEST_CASE("censored of unit_truncated: gamma1 against mpmath") {
  const double bound_cens_ut[7] = {20, 150, 150, 90, 150, 350, 750};
  censored_reference_case<censored_ut_gamma1, ld::gamma1_distrib, 1, 2, 4, 5>(
      "censored<unit_truncated<gamma1>>", "gamma1", 1, bound_cens_ut);
}
