// Parameter derivatives of the unit law operations on laws using quadrature, atoms or mixtures:
// skew t, pseudo-Huber, zero-adjusted gamma, and two-component Gaussian and Student t mixtures.
#include "unit_law_derivative_common.hpp"

#include <laplace/distrib/atom_mixture.hpp>
#include <laplace/distrib/finite_mixture.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/pseudohuber.hpp>
#include <laplace/distrib/skewt.hpp>
#include <laplace/distrib/student_t1.hpp>

namespace ld = laplace::distrib;
using unit_law_test::check_unit_law_derivatives;

TEST_CASE("engine unit law derivatives: skewt") {
  check_unit_law_derivatives("skewt", ld::skewt_distrib{0.0, 1.0, 1.0, 5.0}, 5e-12, 1e-7);
}

TEST_CASE("engine unit law derivatives: pseudohuber") {
  check_unit_law_derivatives("pseudohuber", ld::pseudohuber_distrib{0.0, 1.0, 1.0}, 5e-12, 1e-7);
}

TEST_CASE("engine unit law derivatives: gamma1_adjusted") {
  check_unit_law_derivatives("gamma1_adjusted", ld::zero_adjusted(ld::gamma1_distrib{1.0, 1.0}, 0.0), 5e-12, 1e-7);
}

TEST_CASE("engine unit law derivatives: gaussian1_mixture2") {
  check_unit_law_derivatives("gaussian1_mixture2", ld::finite_mixture_distrib<ld::gaussian1_distrib, 2>{}, 5e-12, 1e-7);
}

TEST_CASE("engine unit law derivatives: student_t1_mixture2") {
  check_unit_law_derivatives("student_t1_mixture2", ld::finite_mixture_distrib<ld::student_t1_distrib, 2>{}, 5e-12, 1e-7);
}
