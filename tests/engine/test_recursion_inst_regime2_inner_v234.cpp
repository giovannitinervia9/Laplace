// The inner passes, vector route (regime) at E = 2 to 4, of the two-state chain, instantiated once for the regime tests (regime_common.hpp).
#include "regime_common.hpp"

LAPLACE_TEST_RECURSION_INNER_VECTOR_AT(, regime_test::poisson_chain, 2)
LAPLACE_TEST_RECURSION_INNER_VECTOR_AT(, regime_test::poisson_chain, 3)
LAPLACE_TEST_RECURSION_INNER_VECTOR_AT(, regime_test::poisson_chain, 4)
