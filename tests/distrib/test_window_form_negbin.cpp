// Windowed form against constant truncation for negbin1 and negbin2.
#include "window_form_common.hpp"

#include <laplace/distrib/negbin1.hpp>
#include <laplace/distrib/negbin2.hpp>

using namespace window_form_test;

TEST_CASE("window form: negbin1") {
  constexpr double bound[3][6] = {{8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}};
  compare_window_form<ld::negbin1_distrib>("negbin1", {{3, 1}, {0.5, 2}, {40, 0.5}}, bound);
}

TEST_CASE("window form: negbin2") {
  constexpr double bound[3][6] = {{8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}};
  compare_window_form<ld::negbin2_distrib>("negbin2", {{3, 1}, {0.5, 2}, {40, 5}}, bound);
}
