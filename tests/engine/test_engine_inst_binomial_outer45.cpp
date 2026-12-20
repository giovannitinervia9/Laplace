// The row kernels of laplace::distrib::binomial_distrib: outer orders 4 and 5, compiled once for the engine tests
// (engine_instances.hpp).
#include "engine_models.hpp"

LAPLACE_TEST_ENGINE_OUTER4(, laplace::distrib::binomial_distrib, false)
LAPLACE_TEST_ENGINE_OUTER5(, laplace::distrib::binomial_distrib, false)
