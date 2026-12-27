// The inner passes at E = 6, 7 of the chain of 3 states, instantiated once for the regime tests (regime_k_common.hpp).
#include "regime_k_common.hpp"

LAPLACE_TEST_RECURSION_INNER_VECTOR_AT(, regime_k_test::poisson_chain3, 6)
LAPLACE_TEST_RECURSION_INNER_VECTOR_AT(, regime_k_test::poisson_chain3, 7)
