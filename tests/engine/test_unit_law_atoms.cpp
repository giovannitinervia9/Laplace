// The unit law operations on laws with a point of mass at zero: F(0-) leaves the mass out, and the sum of the moments of
// the inflated Poisson reaches the zero from counts near 300, with a window too.
#include "unit_law_common.hpp"

#include <laplace/distrib/atom_mixture.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/poisson.hpp>

namespace ld = laplace::distrib;
using unit_law_test::check_unit_law;

TEST_CASE("engine unit law: gamma1 with a point of mass at zero") {
  check_unit_law("gamma1_adjusted", ld::zero_adjusted(ld::gamma1_distrib{1.0, 1.0}, 0.0), {1e-14, 2e-14, 1e-11});
}

TEST_CASE("engine unit law: inflated poisson") {
  using law = ld::atom_mixture_distrib<ld::poisson_distrib, ld::atom_mode::inflated>;
  check_unit_law("poisson_inflated", law{.parent = {1.0}, .atom_alr = {0.0}, .point = {0.0}}, {1e-14, 2e-14, 1e-14});
}
