// The outer recursion passes of laplace::distrib::poisson_distrib, scalar route at E = 1 to 4 (recursion_instances.hpp).
#include "recursion_models.hpp"

LAPLACE_TEST_RECURSION_OUTER_AT(, laplace::distrib::poisson_distrib, 1)
LAPLACE_TEST_RECURSION_OUTER_AT(, laplace::distrib::poisson_distrib, 2)
LAPLACE_TEST_RECURSION_OUTER_AT(, laplace::distrib::poisson_distrib, 3)
LAPLACE_TEST_RECURSION_OUTER_AT(, laplace::distrib::poisson_distrib, 4)
