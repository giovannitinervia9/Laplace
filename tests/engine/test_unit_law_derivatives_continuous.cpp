// Parameter derivatives of the unit law operations on continuous laws with closed distribution functions:
// Gaussian, gamma, Cauchy and Student t, with and without a window per unit.
#include "unit_law_derivative_common.hpp"

#include <laplace/distrib/cauchy.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/student_t1.hpp>

namespace ld = laplace::distrib;
using unit_law_test::check_unit_law_derivatives;

TEST_CASE("engine unit law derivatives: gaussian1") {
  check_unit_law_derivatives("gaussian1", ld::gaussian1_distrib{0.0, 1.0}, 5e-12, 1e-7);
}

TEST_CASE("engine unit law derivatives: gamma1") {
  check_unit_law_derivatives("gamma1", ld::gamma1_distrib{1.0, 1.0}, 5e-12, 1e-7);
}

TEST_CASE("engine unit law derivatives: cauchy") {
  check_unit_law_derivatives("cauchy", ld::cauchy_distrib{0.0, 1.0}, 5e-12, 1e-7);
}

TEST_CASE("engine unit law derivatives: student_t1") {
  check_unit_law_derivatives("student_t1", ld::student_t1_distrib{0.0, 1.0, 5.0}, 5e-12, 1e-7);
}
