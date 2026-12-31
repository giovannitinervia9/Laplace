// Windowed form against constant truncation for gamma2.
#include "window_form_common.hpp"

#include <laplace/distrib/gamma2.hpp>

using namespace window_form_test;

TEST_CASE("window form: gamma2") {
  constexpr double bound[3][6] = {{8, 8, 12, 31, 51, 18}, {8, 12, 8, 30, 33, 21}, {8, 8, 8, 8, 8, 8}};
  compare_window_form<ld::gamma2_distrib>("gamma2", {{2, 1}, {0.7, 1.2}, {30, 9}}, bound);
}
