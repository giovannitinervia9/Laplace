// The row and outer passes of elliptical_copula_distrib and the matching scaled
// multivariate Gaussian, compiled once for the engine tests (copula_instances.hpp).
#include "copula_instances.hpp"

LAPLACE_TEST_COPULA_ALL(, copula_test_inst::copula_law)
LAPLACE_TEST_COPULA_ALL(, copula_test_inst::scaled_gaussian)
