// The inner passes, vector route at E = 3, 4, of the chain of 4 states (regime), instantiated once for the regime tests (regime_k_common.hpp).
#include "regime_k_common.hpp"

LAPLACE_TEST_RECURSION_INNER_VECTOR_AT(, regime_k_test::poisson_mixture4, 3)
LAPLACE_TEST_RECURSION_INNER_VECTOR_AT(, regime_k_test::poisson_mixture4, 4)
