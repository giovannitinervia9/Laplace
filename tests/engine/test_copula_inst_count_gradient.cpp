// The gradient (and the refusal of the expected information) of the copula with two counts, compiled once for the engine tests
// (copula_discrete_instances.hpp).
#include "copula_discrete_instances.hpp"

LAPLACE_TEST_COPULA_ROWS_Q(, copula_test_inst::count_copula, gradient)
LAPLACE_TEST_COPULA_ROWS_Q(, copula_test_inst::count_copula, expected_information)
