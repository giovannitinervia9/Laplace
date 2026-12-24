// The row kernels of engine_test::location_sum_distrib<5> with a smooth_of_value node: rows and outer order 3 (orders
// 4 and 5 in _outer4 and _outer5), compiled once for the engine tests (engine_instances.hpp).
#include "wide_models.hpp"

LAPLACE_TEST_ENGINE_ROWS(, engine_test::location_sum_distrib<5>, true)
LAPLACE_TEST_ENGINE_OUTER3(, engine_test::location_sum_distrib<5>, true)
