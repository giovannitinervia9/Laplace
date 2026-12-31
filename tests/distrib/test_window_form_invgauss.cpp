// Windowed form against constant truncation for invgauss.
#include "window_form_common.hpp"

#include <laplace/distrib/invgauss.hpp>

using namespace window_form_test;

TEST_CASE("window form: invgauss") {
  constexpr double bound[3][6] = {{8, 11, 8, 9, 11, 8}, {8, 8, 8, 11, 9, 10}, {8, 8, 8, 8, 8, 8}};
  compare_window_form<ld::invgauss_distrib>("invgauss", {{1, 1}, {5, 0.1}, {0.5, 3}}, bound);
}
