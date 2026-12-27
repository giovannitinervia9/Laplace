// The unit law operations on mixtures: two Gaussian laws, and two Student t laws whose tails are close powers, so that the
// moments of the mixture are infinite where those of the heavier component are.
#include "unit_law_common.hpp"

#include <laplace/distrib/finite_mixture.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/student_t1.hpp>

namespace ld = laplace::distrib;
using unit_law_test::check_unit_law;

TEST_CASE("engine unit law: mixture of two gaussian1") {
  check_unit_law("gaussian1_mixture2", ld::finite_mixture_distrib<ld::gaussian1_distrib, 2>{}, {1e-14, 2e-14, 1e-14});
}

TEST_CASE("engine unit law: mixture of two student_t1 with close degrees of freedom") {
  check_unit_law("student_t1_mixture2", ld::finite_mixture_distrib<ld::student_t1_distrib, 2>{}, {1e-14, 2e-14, 1e-14});
}
