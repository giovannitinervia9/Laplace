// Windowed form against constant truncation for laplace1 and laplace2.
#include "window_form_common.hpp"

#include <laplace/distrib/laplace1.hpp>
#include <laplace/distrib/laplace2.hpp>

using namespace window_form_test;

TEST_CASE("window form: laplace1") {
  constexpr double bound[3][6] = {{8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}};
  compare_window_form<ld::laplace1_distrib>("laplace1", {{0, 1}, {4, 0.3}, {-20, 5}}, bound);
}

TEST_CASE("window form: laplace2") {
  constexpr double bound[3][6] = {{8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}};
  compare_window_form<ld::laplace2_distrib>("laplace2", {{0, 1}, {4, 3}, {-20, 0.2}}, bound);
}
