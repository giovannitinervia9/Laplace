// The inner passes, scalar route (regime2) at E = 2, and the paths of the two-state chain, instantiated once for the regime tests (regime_common.hpp).
#include "regime_common.hpp"

LAPLACE_TEST_RECURSION_INNER(, regime_test::poisson_chain)
LAPLACE_TEST_RECURSION_INNER_AT(, regime_test::poisson_chain, 2)
