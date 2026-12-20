// finite_mixture_distrib<gamma1_distrib, 3> against the mpmath reference written from the definition
// (tools/reference/distrib_finite_mixture.py): the value and every derivative of orders 1 to 4, a fixed
// sample of orders 5 and 6. One unit per law (finite_mixture_common.hpp).
#include <laplace/distrib/gamma1.hpp>

#include "finite_mixture_common.hpp"

TEST_CASE("finite_mixture: gamma1, K = 3, against mpmath") {
  using M = laplace::distrib::finite_mixture_distrib<laplace::distrib::gamma1_distrib, 3>;
  const double bound[7] = {1e-14, 1e-14, 1e-14, 1e-14, 1e-14, 5e-14, 1e-13};  // orders 0 to 6; gcc worst 2.6e-16, 2.3e-16, 4.8e-16, 4.1e-16, 9.4e-16, 4.4e-15, 9.9e-15
  double err[7];
  finite_mixture_test::check_reference<M>("gamma", bound, err);
}
