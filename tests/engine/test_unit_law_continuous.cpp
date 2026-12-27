// The unit law operations on the Gaussian and the gamma law, with and without a window per unit.
#include "unit_law_common.hpp"

#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>

namespace ld = laplace::distrib;
using unit_law_test::check_unit_law;

TEST_CASE("engine unit law: gaussian1") {
  check_unit_law("gaussian1", ld::gaussian1_distrib{0.0, 1.0}, {1e-14, 2e-14, 1e-14});
}

TEST_CASE("engine unit law: gamma1") { check_unit_law("gamma1", ld::gamma1_distrib{1.0, 1.0}, {1e-14, 2e-14, 1e-14}); }
