// The unit law operations on laws whose moments are infinite or do not exist for some parameters: compared
// exactly, over the whole line and with windows that leave one tail open.
#include "unit_law_common.hpp"

#include <laplace/distrib/cauchy.hpp>
#include <laplace/distrib/student_t1.hpp>

namespace ld = laplace::distrib;
using unit_law_test::check_unit_law;

TEST_CASE("engine unit law: cauchy") { check_unit_law("cauchy", ld::cauchy_distrib{0.0, 1.0}, {1e-14, 2e-14, 1e-14}); }

TEST_CASE("engine unit law: student_t1") {
  check_unit_law("student_t1", ld::student_t1_distrib{0.0, 1.0, 5.0}, {1e-14, 2e-14, 1e-14});
}
