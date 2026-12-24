// The kernel of the unit-truncated law of negbin2, orders 0 to 6, for the test case of test_censored_negbin2.cpp
// (censored_reference.hpp).
#include <laplace/distrib/negbin2.hpp>
#include <laplace/distrib/unit_truncated.hpp>

#include "censored_reference.hpp"

namespace ld = laplace::distrib;

LAPLACE_TEST_CENSORED_ORDERS(, ld::unit_truncated_distrib<ld::negbin2_distrib>, ld::negbin2_distrib, 0, 6)
