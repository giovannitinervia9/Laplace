// The row kernels of laplace::distrib::truncated_distrib<laplace::distrib::gaussian1_distrib>: rows and outer order 3
// (orders 4 and 5 in _outer45), compiled once for the engine tests (engine_instances.hpp).
#include "engine_models.hpp"

LAPLACE_TEST_ENGINE_ROWS(, laplace::distrib::truncated_distrib<laplace::distrib::gaussian1_distrib>, false)
LAPLACE_TEST_ENGINE_OUTER3(, laplace::distrib::truncated_distrib<laplace::distrib::gaussian1_distrib>, false)
