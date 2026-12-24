// The kernel of the derivatives of orders 3 to 4 of the censored law of a unit-truncated negbin2, for the test case of
// test_censored_truncated_negbin2.cpp (censored_reference.hpp).
#include <laplace/distrib/censored.hpp>
#include <laplace/distrib/negbin2.hpp>
#include <laplace/distrib/unit_truncated.hpp>

#include "censored_reference.hpp"

namespace ld = laplace::distrib;
using censored_ut_negbin2 = ld::censored_distrib<ld::unit_truncated_distrib<ld::negbin2_distrib>>;

LAPLACE_TEST_CENSORED_ORDERS(, censored_ut_negbin2, ld::negbin2_distrib, 3, 4)
