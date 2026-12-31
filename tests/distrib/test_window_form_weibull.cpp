// Windowed form against constant truncation for weibull.
#include "window_form_common.hpp"

#include <laplace/distrib/weibull.hpp>

using namespace window_form_test;

TEST_CASE("window form: weibull") {
  constexpr double bound[3][6] = {{8, 9, 8, 8, 8, 11}, {8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}};
  compare_window_form<ld::weibull_distrib>("weibull", {{1, 1}, {3, 0.4}, {0.5, 2}}, bound);
}
