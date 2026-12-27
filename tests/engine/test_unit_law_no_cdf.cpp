// The unit law operations on two laws without a distribution function of their own: the integral of the density.
#include "unit_law_common.hpp"

#include <laplace/distrib/pseudohuber.hpp>
#include <laplace/distrib/skewt.hpp>

namespace ld = laplace::distrib;
using unit_law_test::check_unit_law;

TEST_CASE("engine unit law: skewt") {
  check_unit_law("skewt", ld::skewt_distrib{0.0, 1.0, 1.0, 5.0}, {1e-14, 2e-14, 1e-14});
}

TEST_CASE("engine unit law: pseudohuber") {
  check_unit_law("pseudohuber", ld::pseudohuber_distrib{0.0, 1.0, 1.0}, {1e-14, 2e-14, 1e-14});
}
