// The row passes of elliptical_copula_distrib, compiled once for
// the engine tests (copula_instances.hpp).
#include "copula_instances.hpp"

LAPLACE_TEST_COPULA_ROWS_Q(, copula_test_inst::copula_law, value)
LAPLACE_TEST_COPULA_ROWS_Q(, copula_test_inst::copula_law, gradient)
LAPLACE_TEST_COPULA_ROWS_Q(, copula_test_inst::copula_law, observed_information)
LAPLACE_TEST_COPULA_ROWS_Q(, copula_test_inst::copula_law, expected_information)
