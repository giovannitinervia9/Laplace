// The inner recursion passes of laplace::distrib::student_t1_distrib, vector route at E = 1, 2 (recursion_instances.hpp).
#include "recursion_models.hpp"

LAPLACE_TEST_RECURSION_INNER_VECTOR_AT(, laplace::distrib::student_t1_distrib, 1)
LAPLACE_TEST_RECURSION_INNER_VECTOR_AT(, laplace::distrib::student_t1_distrib, 2)
