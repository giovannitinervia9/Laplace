// Windowed form against constant truncation for pig.
#include "window_form_common.hpp"

#include <laplace/distrib/pig.hpp>

using namespace window_form_test;

TEST_CASE("window form: pig") {
  constexpr double bound[3][6] = {{8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}};
  compare_window_form<ld::pig_distrib>("pig", {{3, 1}, {0.5, 2}, {40, 0.5}}, bound);
}
