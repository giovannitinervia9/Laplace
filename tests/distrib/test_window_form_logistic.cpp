// Windowed form against constant truncation for logistic.
#include "window_form_common.hpp"

#include <laplace/distrib/logistic.hpp>

using namespace window_form_test;

TEST_CASE("window form: logistic") {
  constexpr double bound[3][6] = {{8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}};
  compare_window_form<ld::logistic_distrib>("logistic", {{0, 1}, {4, 0.3}, {-20, 5}}, bound);
}
