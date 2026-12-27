// The gradient (and the refusal of the expected information) of the censored multivariate Gaussian by precision,
// compiled once for the engine tests (censored_vector_instances.hpp).
#include "censored_vector_instances.hpp"

LAPLACE_TEST_VECTOR_ROWS_Q(, vector_test_inst::censored_mvg2, gradient)
LAPLACE_TEST_VECTOR_ROWS_Q(, vector_test_inst::censored_mvg2, expected_information)
