// finite_mixture_distrib<poisson_distrib, 2> against the mpmath reference written from the definition
// (tools/reference/distrib_finite_mixture.py): the value and every derivative of orders 1 to 4, a fixed
// sample of orders 5 and 6. One unit per law (finite_mixture_common.hpp).
#include <laplace/distrib/poisson.hpp>

#include "finite_mixture_common.hpp"

TEST_CASE("finite_mixture: poisson, K = 2, against mpmath") {
  using M = laplace::distrib::finite_mixture_distrib<laplace::distrib::poisson_distrib, 2>;
  const double bound[7] = {1e-14, 1e-14, 1e-14, 1e-14, 1e-14, 1e-14, 2e-14};  // orders 0 to 6; gcc worst 2.3e-16, 2.3e-16, 1.6e-16, 6.8e-16, 7.9e-16, 3.7e-16, 1.4e-15
  double err[7];
  finite_mixture_test::check_reference<M>("poisson", bound, err);
}
