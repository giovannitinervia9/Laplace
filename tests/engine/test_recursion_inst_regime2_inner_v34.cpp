// The inner passes, vector route at E = 3, 4, of the two-state chain (regime2), instantiated once for the regime tests (regime_common.hpp).
#include "regime_common.hpp"

LAPLACE_TEST_RECURSION_INNER_VECTOR_AT(, regime_test::poisson_mixture, 3)
LAPLACE_TEST_RECURSION_INNER_VECTOR_AT(, regime_test::poisson_mixture, 4)
