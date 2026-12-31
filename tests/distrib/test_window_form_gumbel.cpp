// Windowed form against constant truncation for gumbel.
#include "window_form_common.hpp"

#include <laplace/distrib/gumbel.hpp>

using namespace window_form_test;

TEST_CASE("window form: gumbel") {
  constexpr double bound[3][6] = {{8, 8, 9, 8, 8, 8}, {8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}};
  compare_window_form<ld::gumbel_distrib>("gumbel", {{0, 1}, {4, 0.3}, {-20, 5}}, bound);
}
