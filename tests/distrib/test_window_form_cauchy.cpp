// Windowed form against constant truncation for cauchy.
#include "window_form_common.hpp"

#include <laplace/distrib/cauchy.hpp>

using namespace window_form_test;

TEST_CASE("window form: cauchy") {
  constexpr double bound[3][6] = {{8, 8, 8, 8, 8, 8}, {8, 8, 10, 9, 10, 18}, {8, 8, 8, 8, 8, 8}};
  compare_window_form<ld::cauchy_distrib>("cauchy", {{0, 1}, {4, 0.3}, {-20, 5}}, bound);
}
