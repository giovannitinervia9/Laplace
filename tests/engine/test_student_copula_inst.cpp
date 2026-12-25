// The row passes of the Student t copula, compiled once for the engine tests (student_copula_instances.hpp).
#include "student_copula_instances.hpp"

LAPLACE_TEST_COPULA_ROWS_Q(, copula_test_inst::student_copula_law, value)
LAPLACE_TEST_COPULA_ROWS_Q(, copula_test_inst::student_copula_law, gradient)
LAPLACE_TEST_COPULA_ROWS_Q(, copula_test_inst::student_copula_law, observed_information)
LAPLACE_TEST_COPULA_ROWS_Q(, copula_test_inst::student_copula_law, expected_information)
