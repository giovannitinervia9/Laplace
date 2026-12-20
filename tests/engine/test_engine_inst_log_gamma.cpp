// The row kernels of laplace::distrib::transformed_distrib<laplace::distrib::gamma1_distrib>: rows and outer order 3
// (orders 4 and 5 in _outer45), compiled once for the engine tests (engine_instances.hpp).
#include "engine_models.hpp"

LAPLACE_TEST_ENGINE_ROWS(, laplace::distrib::transformed_distrib<laplace::distrib::gamma1_distrib>, false)
LAPLACE_TEST_ENGINE_OUTER3(, laplace::distrib::transformed_distrib<laplace::distrib::gamma1_distrib>, false)
