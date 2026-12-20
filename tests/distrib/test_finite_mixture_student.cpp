// finite_mixture_distrib<student_t1_distrib, 2> against the mpmath reference written from the definition
// (tools/reference/distrib_finite_mixture.py): the value and every derivative of orders 1 to 4, a fixed
// sample of orders 5 and 6. One unit per law (finite_mixture_common.hpp).
#include <laplace/distrib/student_t1.hpp>

#include "finite_mixture_common.hpp"

TEST_CASE("finite_mixture: student_t1, K = 2, against mpmath") {
  using M = laplace::distrib::finite_mixture_distrib<laplace::distrib::student_t1_distrib, 2>;
  const double bound[7] = {1e-14, 1e-14, 1e-14, 1e-14, 1e-14, 1e-14, 2e-14};  // orders 0 to 6; gcc worst 1.3e-16, 3.8e-16, 2.1e-16, 1.8e-16, 6.1e-16, 6.7e-16, 1.3e-15
  double err[7];
  finite_mixture_test::check_reference<M>("student", bound, err);
}
