// The inner recursion passes of laplace::distrib::poisson_distrib, vector route at E = 3, 4 (recursion_instances.hpp).
#include "recursion_models.hpp"

LAPLACE_TEST_RECURSION_INNER_VECTOR_AT(, laplace::distrib::poisson_distrib, 3)
LAPLACE_TEST_RECURSION_INNER_VECTOR_AT(, laplace::distrib::poisson_distrib, 4)
