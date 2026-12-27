// The kernel of the unit-truncated law, orders 5 and 6, of negbin2, for the test cases of
// test_censored_negbin2.cpp (censored_reference.hpp).
#include <laplace/distrib/censored.hpp>
#include <laplace/distrib/negbin2.hpp>
#include <laplace/distrib/unit_truncated.hpp>

#include "censored_reference.hpp"

namespace ld = laplace::distrib;

LAPLACE_TEST_CENSORED_ORDERS(, ld::unit_truncated_distrib<ld::negbin2_distrib>, ld::negbin2_distrib, 5, 6)
