// Windowed form against constant truncation for exponential.
#include "window_form_common.hpp"

#include <laplace/distrib/exponential.hpp>

using namespace window_form_test;

TEST_CASE("window form: exponential") {
  constexpr double bound[3][6] = {{8, 10, 8, 9, 8, 13}, {8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}};
  compare_window_form<ld::exponential_distrib>("exponential", {{1}, {0.2}, {50}}, bound);
}
