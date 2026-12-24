// The kernel of the derivatives of orders 3 to 4 of the censored law of a unit-truncated gamma1, for the test case of
// test_censored_truncated_gamma1.cpp (censored_reference.hpp).
#include <laplace/distrib/censored.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/unit_truncated.hpp>

#include "censored_reference.hpp"

namespace ld = laplace::distrib;
using censored_ut_gamma1 = ld::censored_distrib<ld::unit_truncated_distrib<ld::gamma1_distrib>>;

LAPLACE_TEST_CENSORED_ORDERS(, censored_ut_gamma1, ld::gamma1_distrib, 3, 4)
