// The row kernels of laplace::distrib::truncated_distrib<laplace::distrib::negbin2_distrib>: rows and outer order 3
// (order 4 in _outer4 and _outer4e), compiled once for the engine tests (engine_instances.hpp).
#include "engine_models.hpp"

LAPLACE_TEST_ENGINE_ROWS(, laplace::distrib::truncated_distrib<laplace::distrib::negbin2_distrib>, false)
LAPLACE_TEST_ENGINE_OUTER3(, laplace::distrib::truncated_distrib<laplace::distrib::negbin2_distrib>, false)
