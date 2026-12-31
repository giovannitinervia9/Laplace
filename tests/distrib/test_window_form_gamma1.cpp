// Windowed form against constant truncation for gamma1.
#include "window_form_common.hpp"

#include <laplace/distrib/gamma1.hpp>

using namespace window_form_test;

TEST_CASE("window form: gamma1") {
  constexpr double bound[3][6] = {{8, 9, 14, 8, 8, 10}, {8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}};
  compare_window_form<ld::gamma1_distrib>("gamma1", {{2, 0.5}, {0.7, 2.5}, {30, 0.04}}, bound);
}
