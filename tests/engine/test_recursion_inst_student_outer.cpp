// The outer recursion passes of engine_test::held_student, instantiated once for every recursion test (recursion_instances.hpp).
#include "recursion_models.hpp"

LAPLACE_TEST_RECURSION_OUTER(, engine_test::held_student)
LAPLACE_TEST_RECURSION_OUTER_AT(, engine_test::held_student, 1)
LAPLACE_TEST_RECURSION_OUTER_AT(, engine_test::held_student, 2)
