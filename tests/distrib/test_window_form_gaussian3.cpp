// Windowed form against constant truncation for gaussian3.
#include "window_form_common.hpp"

#include <laplace/distrib/gaussian3.hpp>

using namespace window_form_test;

TEST_CASE("window form: gaussian3") {
  constexpr double bound[3][6] = {{8, 8, 8, 9, 8, 8}, {8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}};
  compare_window_form<ld::gaussian3_distrib>("gaussian3", {{0, 1}, {3, 5}, {-20, 0.1}}, bound);
}
