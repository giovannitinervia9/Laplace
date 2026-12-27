// The unit law operations on two laws of counts: the left limit of F is F one count below.
#include "unit_law_common.hpp"

#include <laplace/distrib/negbin2.hpp>
#include <laplace/distrib/poisson.hpp>

namespace ld = laplace::distrib;
using unit_law_test::check_unit_law;

TEST_CASE("engine unit law: poisson") { check_unit_law("poisson", ld::poisson_distrib{1.0}, {1e-14, 2e-14, 1e-14}); }

TEST_CASE("engine unit law: negbin2") { check_unit_law("negbin2", ld::negbin2_distrib{1.0, 1.0}, {1e-14, 2e-14, 1e-14}); }
