// The row kernels of engine_test::location_sum_distrib<12>: rows and outer order 3 (orders 4 and 5 in _outer45),
// compiled once for the engine tests (engine_instances.hpp).
#include "wide_models.hpp"

LAPLACE_TEST_ENGINE_ROWS(, engine_test::location_sum_distrib<12>, false)
LAPLACE_TEST_ENGINE_OUTER3(, engine_test::location_sum_distrib<12>, false)
