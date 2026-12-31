// Windowed form against constant truncation for geometric.
#include "window_form_common.hpp"

#include <laplace/distrib/geometric.hpp>

using namespace window_form_test;

TEST_CASE("window form: geometric") {
  constexpr double bound[3][6] = {{8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}};
  compare_window_form<ld::geometric_distrib>("geometric", {{2}, {0.3}, {30}}, bound);
}
