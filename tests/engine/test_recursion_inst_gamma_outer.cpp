// The outer recursion passes of laplace::distrib::gamma1_distrib, instantiated once for every recursion test (recursion_instances.hpp).
#include "recursion_models.hpp"

LAPLACE_TEST_RECURSION_OUTER(, laplace::distrib::gamma1_distrib)
LAPLACE_TEST_RECURSION_OUTER_AT(, laplace::distrib::gamma1_distrib, 1)
LAPLACE_TEST_RECURSION_OUTER_AT(, laplace::distrib::gamma1_distrib, 2)
