// The row kernels of censored_fit_test::cens_poisson: rows and outer order 3 (orders 4 and 5 in _outer4 and _outer5), compiled once for
// the censored engine tests (engine_instances.hpp).
#include "censored_fit.hpp"

LAPLACE_TEST_ENGINE_ROWS(, censored_fit_test::cens_poisson, false)
LAPLACE_TEST_ENGINE_OUTER3(, censored_fit_test::cens_poisson, false)
