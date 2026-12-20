// finite_mixture_distrib<gaussian1_distrib, 2> against the mpmath reference written from the definition
// (tools/reference/distrib_finite_mixture.py): the value and every derivative of orders 1 to 4, a fixed
// sample of orders 5 and 6; log F and log(1 - F) to order 4. One unit per law (finite_mixture_common.hpp).
#include <laplace/distrib/gaussian1.hpp>

#include "finite_mixture_common.hpp"

TEST_CASE("finite_mixture: gaussian1, K = 2, against mpmath") {
  using M = laplace::distrib::finite_mixture_distrib<laplace::distrib::gaussian1_distrib, 2>;
  const double bound[7] = {1e-14, 2e-12, 1e-14, 1e-14, 1e-14, 1e-14, 1e-14};  // orders 0 to 6; gcc worst 5.7e-16, 4.7e-13 (log F at y = 4, where log F = -3.5e-5: the difference of the two log-sum-exps), 1.1e-15, 8.9e-16, 6.0e-16, 7.9e-16, 5.0e-16
  double err[7];
  finite_mixture_test::check_reference<M>("gaussian", bound, err);
}
