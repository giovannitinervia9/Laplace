// The gradient (and the refusal of the expected information) of the copula with two binary components, compiled once for the engine tests
// (copula_discrete_instances.hpp).
#include "copula_discrete_instances.hpp"

LAPLACE_TEST_COPULA_ROWS_Q(, copula_test_inst::binary_copula, gradient)
LAPLACE_TEST_COPULA_ROWS_Q(, copula_test_inst::binary_copula, expected_information)
