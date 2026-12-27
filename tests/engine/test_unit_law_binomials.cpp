// The unit law operations on laws with a data field, a size that changes with the unit.
#include "unit_law_common.hpp"

#include <laplace/distrib/betabinom.hpp>
#include <laplace/distrib/binomial.hpp>

namespace ld = laplace::distrib;
using unit_law_test::check_unit_law;

TEST_CASE("engine unit law: binomial") { check_unit_law("binomial", ld::binomial_distrib{0.5, 1.0}, {1e-14, 2e-14, 1e-14}); }

TEST_CASE("engine unit law: betabinom") { check_unit_law("betabinom", ld::betabinom_distrib{0.5, 0.1, 1.0}, {1e-14, 2e-14, 1e-14}); }
