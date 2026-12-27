// The inner passes, vector route (regime) at E = 4, 5, of the two-state chain, instantiated once for the regime tests (regime_common.hpp).
#include "regime_common.hpp"

LAPLACE_TEST_RECURSION_INNER_VECTOR_AT(, regime_test::poisson_chain, 4)
LAPLACE_TEST_RECURSION_INNER_VECTOR_AT(, regime_test::poisson_chain, 5)
