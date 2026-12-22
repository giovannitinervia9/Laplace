// The row kernels of laplace::distrib::truncated_distrib<laplace::distrib::negbin2_distrib>: outer order 4 (order 5
// in _outer5: together they compiled in 10.3 minutes under nvcc), compiled
// once for the engine tests (engine_instances.hpp).
#include "engine_models.hpp"

LAPLACE_TEST_ENGINE_OUTER4(, laplace::distrib::truncated_distrib<laplace::distrib::negbin2_distrib>, false)
