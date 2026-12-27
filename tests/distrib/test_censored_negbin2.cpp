// Censored and unit-truncated laws for negbin2, log-likelihood and derivatives to order 6
// against mpmath references (tests/data/reference/distrib_censored.csv). The kernels of the
// orders 5 and 6 are compiled in test_censored_negbin2_orders56.cpp, those of the unit-truncated law in
// test_censored_negbin2_window.cpp and _window_orders56.cpp, that of log P(W) in _window_mass.cpp: nvcc takes
// minutes on each.
#include <laplace/distrib/censored.hpp>
#include <laplace/distrib/negbin2.hpp>
#include <laplace/distrib/unit_truncated.hpp>

#include "censored_reference.hpp"

#include <doctest/doctest.h>

namespace ld = laplace::distrib;

LAPLACE_TEST_CENSORED_WINDOW(extern, ld::negbin2_distrib)
LAPLACE_TEST_CENSORED_ORDERS(extern, ld::censored_distrib<ld::negbin2_distrib>, ld::negbin2_distrib, 5, 6)
LAPLACE_TEST_CENSORED_ORDERS(extern, ld::unit_truncated_distrib<ld::negbin2_distrib>, ld::negbin2_distrib, 0, 4)
LAPLACE_TEST_CENSORED_ORDERS(extern, ld::unit_truncated_distrib<ld::negbin2_distrib>, ld::negbin2_distrib, 5, 6)

TEST_CASE("censored and unit_truncated: negbin2 against mpmath") {
  const double bound_cens[7] = {7, 25, 40, 45, 150, 950, 250};
  const double bound_ut[7] = {4, 7, 20, 9, 25, 55, 90};
  censored_reference_case<ld::censored_distrib<ld::negbin2_distrib>, ld::negbin2_distrib, 4>(
      "censored<negbin2>", "negbin2", 0, bound_cens);
  censored_reference_case<ld::unit_truncated_distrib<ld::negbin2_distrib>, ld::negbin2_distrib, 4>(
      "unit_truncated<negbin2>", "negbin2", 2, bound_ut);
}
