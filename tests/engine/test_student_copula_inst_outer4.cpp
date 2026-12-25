// The outer pass of order 4 of the Student t copula, compiled once for the engine tests
// (student_copula_instances.hpp).
#include "student_copula_instances.hpp"

LAPLACE_TEST_COPULA_OUTER(, copula_test_inst::student_copula_law, 4)
