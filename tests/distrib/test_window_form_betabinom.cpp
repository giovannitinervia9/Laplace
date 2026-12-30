// Windowed form against constant truncation for betabinom.
#include "window_form_common.hpp"

#include <laplace/distrib/betabinom.hpp>

using namespace window_form_test;

TEST_CASE("window form: betabinom") {
  constexpr double bound[3][6] = {{8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}};
  compare_window_form<ld::betabinom_distrib>("betabinom", {{0.4, 0.3}, {0.05, 1}, {0.9, 0.05}}, bound, 12.0);
}
