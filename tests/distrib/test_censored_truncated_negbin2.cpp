// Censored law of a unit-truncated one for negbin2, log-likelihood and derivatives to order 6
// against mpmath references (tests/data/reference/distrib_censored.csv). The kernels of the
// orders 2 to 6 are compiled in test_censored_truncated_negbin2_order2.cpp, _orders34.cpp, _order5.cpp and
// _order6.cpp, that of log P(W) in test_censored_negbin2_window_mass.cpp: nvcc takes minutes on each.
#include <laplace/distrib/censored.hpp>
#include <laplace/distrib/negbin2.hpp>
#include <laplace/distrib/unit_truncated.hpp>

#include "censored_reference.hpp"

#include <doctest/doctest.h>

namespace ld = laplace::distrib;
using censored_ut_negbin2 = ld::censored_distrib<ld::unit_truncated_distrib<ld::negbin2_distrib>>;

LAPLACE_TEST_CENSORED_WINDOW(extern, ld::negbin2_distrib)
LAPLACE_TEST_CENSORED_ORDERS(extern, censored_ut_negbin2, ld::negbin2_distrib, 2, 2)
LAPLACE_TEST_CENSORED_ORDERS(extern, censored_ut_negbin2, ld::negbin2_distrib, 3, 4)
LAPLACE_TEST_CENSORED_ORDERS(extern, censored_ut_negbin2, ld::negbin2_distrib, 5, 5)
LAPLACE_TEST_CENSORED_ORDERS(extern, censored_ut_negbin2, ld::negbin2_distrib, 6, 6)

TEST_CASE("censored of unit_truncated: negbin2 against mpmath") {
  const double bound_cens_ut[7] = {7, 40, 40, 45, 150, 950, 300};
  censored_reference_case<censored_ut_negbin2, ld::negbin2_distrib, 1, 2, 4, 5>(
      "censored<unit_truncated<negbin2>>", "negbin2", 1, bound_cens_ut);
}
