// The outer passes, vector route at E = 8, of the chain of 4 states (regime), instantiated once for the regime tests (regime_k_common.hpp).
#include "regime_k_common.hpp"

LAPLACE_TEST_RECURSION_OUTER_VECTOR_AT(, regime_k_test::poisson_mixture4, 8)
