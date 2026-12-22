// The row kernels of mixture_test::gaussian_mixture: outer order 4 with the expected information, compiled once for the
// engine tests (engine_instances.hpp). A recorded exception to the ten minutes of nvcc per test unit: it takes 29,
// and it is one kernel, which cannot be split across files.
#include "mixture_common.hpp"

LAPLACE_TEST_ENGINE_OUTER_AT(, mixture_test::gaussian_mixture, 4, expected, false)
