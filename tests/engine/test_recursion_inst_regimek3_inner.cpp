// The inner passes and paths, scalar route at E = 1 to 4, of the chain of 3 states (regime), instantiated once for the regime tests (regime_k_common.hpp).
#include "regime_k_common.hpp"

LAPLACE_TEST_RECURSION_INNER(, regime_k_test::poisson_mixture3)
LAPLACE_TEST_RECURSION_EACH_E(LAPLACE_TEST_RECURSION_INNER_AT, , regime_k_test::poisson_mixture3)
