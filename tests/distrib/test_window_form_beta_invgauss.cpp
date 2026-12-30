// Windowed form against constant truncation for beta and invgauss.
#include "window_form_common.hpp"

#include <laplace/distrib/beta.hpp>
#include <laplace/distrib/invgauss.hpp>

using namespace window_form_test;

TEST_CASE("window form: beta") {
  constexpr double bound[3][6] = {{8, 13, 8, 16, 38, 49}, {8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}};
  compare_window_form<ld::beta_distrib>("beta", {{0.4, 5}, {0.1, 20}, {0.7, 1.6}}, bound);
}

TEST_CASE("window form: invgauss") {
  constexpr double bound[3][6] = {{8, 11, 8, 9, 11, 8}, {8, 8, 8, 11, 9, 10}, {8, 8, 8, 8, 8, 8}};
  compare_window_form<ld::invgauss_distrib>("invgauss", {{1, 1}, {5, 0.1}, {0.5, 3}}, bound);
}
