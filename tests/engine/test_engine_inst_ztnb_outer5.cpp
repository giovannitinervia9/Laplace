// The row kernels of laplace::distrib::truncated_distrib<laplace::distrib::negbin2_distrib>: outer order 5, compiled once
// for the engine tests (engine_instances.hpp). A recorded exception to the ten minutes of nvcc per test unit: it takes 13,
// and it is one kernel, which cannot be split across files.
#include "engine_models.hpp"

LAPLACE_TEST_ENGINE_OUTER5(, laplace::distrib::truncated_distrib<laplace::distrib::negbin2_distrib>, false)
