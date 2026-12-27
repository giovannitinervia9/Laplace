// The inner passes at E = 4, 5 of the chain of 3 states, instantiated once for the regime tests (regime_k_common.hpp).
#include "regime_k_common.hpp"

LAPLACE_TEST_RECURSION_INNER_VECTOR_AT(, regime_k_test::poisson_chain3, 4)
LAPLACE_TEST_RECURSION_INNER_VECTOR_AT(, regime_k_test::poisson_chain3, 5)
