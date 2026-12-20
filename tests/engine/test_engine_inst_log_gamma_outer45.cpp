// The row kernels of laplace::distrib::transformed_distrib<laplace::distrib::gamma1_distrib>: outer orders 4 and 5,
// compiled once for the engine tests (engine_instances.hpp).
#include "engine_models.hpp"

LAPLACE_TEST_ENGINE_OUTER4(, laplace::distrib::transformed_distrib<laplace::distrib::gamma1_distrib>, false)
LAPLACE_TEST_ENGINE_OUTER5(, laplace::distrib::transformed_distrib<laplace::distrib::gamma1_distrib>, false)
