// Windowed form against constant truncation for lognormal1.
#include "window_form_common.hpp"

#include <laplace/distrib/lognormal1.hpp>

using namespace window_form_test;

TEST_CASE("window form: lognormal1") {
  constexpr double bound[3][6] = {{8, 8, 10, 8, 8, 8}, {8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}};
  compare_window_form<ld::lognormal1_distrib>("lognormal1", {{0, 1}, {1.5, 0.1}, {-2, 2}}, bound);
}
