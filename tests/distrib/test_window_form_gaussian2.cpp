// Windowed form against constant truncation for gaussian2.
#include "window_form_common.hpp"

#include <laplace/distrib/gaussian2.hpp>

using namespace window_form_test;

TEST_CASE("window form: gaussian2") {
  constexpr double bound[3][6] = {{8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}};
  compare_window_form<ld::gaussian2_distrib>("gaussian2", {{0, 1}, {3, 0.2}, {-20, 9}}, bound);
}
