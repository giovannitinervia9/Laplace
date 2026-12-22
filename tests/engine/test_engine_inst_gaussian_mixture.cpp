// The row kernels of mixture_test::gaussian_mixture: rows and outer order 3 (orders 4 and 5 in _outer45 and _outer4e), compiled
// once for the engine tests (engine_instances.hpp).
#include "mixture_common.hpp"

LAPLACE_TEST_ENGINE_ROWS(, mixture_test::gaussian_mixture, false)
LAPLACE_TEST_ENGINE_OUTER3(, mixture_test::gaussian_mixture, false)
