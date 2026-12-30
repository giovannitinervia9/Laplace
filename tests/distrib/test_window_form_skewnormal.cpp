// Windowed form against constant truncation for skewnormal.
#include "window_form_common.hpp"

#include <laplace/distrib/skewnormal.hpp>

using namespace window_form_test;

TEST_CASE("window form: skewnormal") {
  constexpr double bound[3][6] = {{8, 9, 27, 93, 300, 410}, {8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}};
  compare_window_form<ld::skewnormal_distrib>("skewnormal", {{0, 1, 0.5}, {4, 0.3, -0.8}, {-20, 5, 0.1}}, bound);
}
