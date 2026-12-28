// Parameter derivatives of the unit law operations on count laws:
// Poisson, negative binomial, binomial, beta-binomial and zero-inflated Poisson.
#include "unit_law_derivative_common.hpp"

#include <laplace/distrib/atom_mixture.hpp>
#include <laplace/distrib/betabinom.hpp>
#include <laplace/distrib/binomial.hpp>
#include <laplace/distrib/negbin2.hpp>
#include <laplace/distrib/poisson.hpp>

namespace ld = laplace::distrib;
using unit_law_test::check_unit_law_derivatives;

TEST_CASE("engine unit law derivatives: poisson") {
  check_unit_law_derivatives("poisson", ld::poisson_distrib{1.0}, 5e-12, 1e-7);
}

TEST_CASE("engine unit law derivatives: negbin2") {
  check_unit_law_derivatives("negbin2", ld::negbin2_distrib{1.0, 1.0}, 5e-12, 1e-7);
}

TEST_CASE("engine unit law derivatives: binomial") {
  check_unit_law_derivatives("binomial", ld::binomial_distrib{0.5, 1.0}, 5e-12, 1e-7);
}

TEST_CASE("engine unit law derivatives: betabinom") {
  check_unit_law_derivatives("betabinom", ld::betabinom_distrib{0.5, 0.1, 1.0}, 5e-12, 1e-7);
}

TEST_CASE("engine unit law derivatives: poisson_inflated") {
  using law = ld::atom_mixture_distrib<ld::poisson_distrib, ld::atom_mode::inflated>;
  check_unit_law_derivatives("poisson_inflated", law{.parent = {1.0}, .atom_alr = {0.0}, .point = {0.0}}, 5e-12, 1e-7);
}
