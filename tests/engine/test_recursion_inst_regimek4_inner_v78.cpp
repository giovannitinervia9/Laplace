// The inner passes at E = 7, 8 of the chain of 4 states, instantiated once for the regime tests (regime_k_common.hpp).
#include "regime_k_common.hpp"

LAPLACE_TEST_RECURSION_INNER_VECTOR_AT(, regime_k_test::poisson_chain4, 7)
LAPLACE_TEST_RECURSION_INNER_VECTOR_AT(, regime_k_test::poisson_chain4, 8)
