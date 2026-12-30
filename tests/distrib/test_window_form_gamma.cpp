// Windowed form against constant truncation for gamma1 and gamma2.
#include "window_form_common.hpp"

#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gamma2.hpp>

using namespace window_form_test;

TEST_CASE("window form: gamma1") {
  constexpr double bound[3][6] = {{8, 9, 14, 8, 8, 10}, {8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}};
  compare_window_form<ld::gamma1_distrib>("gamma1", {{2, 0.5}, {0.7, 2.5}, {30, 0.04}}, bound);
}

TEST_CASE("window form: gamma2") {
  constexpr double bound[3][6] = {{8, 8, 12, 31, 51, 18}, {8, 12, 8, 30, 33, 21}, {8, 8, 8, 8, 8, 8}};
  compare_window_form<ld::gamma2_distrib>("gamma2", {{2, 1}, {0.7, 1.2}, {30, 9}}, bound);
}
