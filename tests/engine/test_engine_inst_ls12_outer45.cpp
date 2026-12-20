// The row kernels of engine_test::location_sum_distrib<12>: outer orders 4 and 5, compiled once for the engine tests
// (engine_instances.hpp).
#include "wide_models.hpp"

LAPLACE_TEST_ENGINE_OUTER4(, engine_test::location_sum_distrib<12>, false)
LAPLACE_TEST_ENGINE_OUTER5(, engine_test::location_sum_distrib<12>, false)
