// Windowed form against constant truncation for skewt.
#include "window_form_common.hpp"

#include <laplace/distrib/skewt.hpp>

using namespace window_form_test;

TEST_CASE("window form: skewt" * doctest::test_suite("slow")) {
  constexpr double bound[3][6] = {{8, 8, 17, 24, 33, 33}, {8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}};
  compare_window_form<ld::skewt_distrib>("skewt", {{0, 1, 2, 6}}, bound);
}
