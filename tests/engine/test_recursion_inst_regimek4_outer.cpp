// The outer passes, scalar route at E = 1, 2, of the chain of 4 states (regime), instantiated once for the regime tests (regime_k_common.hpp).
#include "regime_k_common.hpp"

LAPLACE_TEST_RECURSION_OUTER(, regime_k_test::poisson_mixture4)
LAPLACE_TEST_RECURSION_OUTER_AT(, regime_k_test::poisson_mixture4, 1)
LAPLACE_TEST_RECURSION_OUTER_AT(, regime_k_test::poisson_mixture4, 2)
