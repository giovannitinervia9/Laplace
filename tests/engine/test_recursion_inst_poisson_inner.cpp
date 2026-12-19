// The inner recursion passes of laplace::distrib::poisson_distrib, instantiated once for every recursion test (recursion_instances.hpp).
#include "recursion_models.hpp"

LAPLACE_TEST_RECURSION_INNER(, laplace::distrib::poisson_distrib)
LAPLACE_TEST_RECURSION_INNER_AT(, laplace::distrib::poisson_distrib, 1)
LAPLACE_TEST_RECURSION_INNER_AT(, laplace::distrib::poisson_distrib, 2)
