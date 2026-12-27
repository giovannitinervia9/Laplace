// The gradient (and the refusal of the expected information) of the censored copula of a Gaussian and a binary component,
// compiled once for the engine tests (censored_vector_instances.hpp).
#include "censored_vector_instances.hpp"

LAPLACE_TEST_VECTOR_ROWS_Q(, vector_test_inst::censored_copula, gradient)
LAPLACE_TEST_VECTOR_ROWS_Q(, vector_test_inst::censored_copula, expected_information)
