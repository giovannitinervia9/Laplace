// The paths and the inner passes at E = 3 of the chain of 3 states, instantiated once for the regime tests (regime_k_common.hpp).
#include "regime_k_common.hpp"

LAPLACE_TEST_RECURSION_INNER(, regime_k_test::poisson_chain3)
LAPLACE_TEST_RECURSION_OUTER(, regime_k_test::poisson_chain3)
LAPLACE_TEST_RECURSION_INNER_VECTOR_AT(, regime_k_test::poisson_chain3, 3)
