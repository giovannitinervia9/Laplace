// The row kernels of engine_test::location_sum_distrib<5> with a smooth_of_value node: outer orders 4 and 5, compiled
// once for the engine tests (engine_instances.hpp).
#include "wide_models.hpp"

LAPLACE_TEST_ENGINE_OUTER4(, engine_test::location_sum_distrib<5>, true)
LAPLACE_TEST_ENGINE_OUTER5(, engine_test::location_sum_distrib<5>, true)
