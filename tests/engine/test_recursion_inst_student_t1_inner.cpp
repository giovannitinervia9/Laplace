// The inner recursion passes of laplace::distrib::student_t1_distrib, instantiated once for every recursion test (recursion_instances.hpp).
#include "recursion_models.hpp"

LAPLACE_TEST_RECURSION_INNER(, laplace::distrib::student_t1_distrib)
LAPLACE_TEST_RECURSION_INNER_AT(, laplace::distrib::student_t1_distrib, 1)
LAPLACE_TEST_RECURSION_INNER_AT(, laplace::distrib::student_t1_distrib, 2)
