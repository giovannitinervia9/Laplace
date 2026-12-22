// The row kernels of mixture_test::gaussian_mixture: outer orders 4 and 5 with the observed information (order 4 with
// the expected one in _outer4e), compiled once for the engine tests (engine_instances.hpp).
#include "mixture_common.hpp"

LAPLACE_TEST_ENGINE_OUTER_AT(, mixture_test::gaussian_mixture, 4, observed, false)
LAPLACE_TEST_ENGINE_OUTER5(, mixture_test::gaussian_mixture, false)
