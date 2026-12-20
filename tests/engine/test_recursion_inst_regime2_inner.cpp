// The inner passes and paths, scalar route at E = 1, 2, of the two-state chain (regime2), instantiated once for the regime tests (regime_common.hpp).
#include "regime_common.hpp"

LAPLACE_TEST_RECURSION_INNER(, regime_test::poisson_mixture)
LAPLACE_TEST_RECURSION_INNER_AT(, regime_test::poisson_mixture, 1)
LAPLACE_TEST_RECURSION_INNER_AT(, regime_test::poisson_mixture, 2)
