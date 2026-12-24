// The kernel of the derivatives of orders 4 to 6 of the censored law of a unit-truncated gaussian1, for the test case of
// test_censored_truncated_gaussian1.cpp (censored_reference.hpp).
#include <laplace/distrib/censored.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/unit_truncated.hpp>

#include "censored_reference.hpp"

namespace ld = laplace::distrib;
using censored_ut_gaussian1 = ld::censored_distrib<ld::unit_truncated_distrib<ld::gaussian1_distrib>>;

LAPLACE_TEST_CENSORED_ORDERS(, censored_ut_gaussian1, ld::gaussian1_distrib, 4, 6)
