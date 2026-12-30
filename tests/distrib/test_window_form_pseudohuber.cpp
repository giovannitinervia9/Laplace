// Windowed form against constant truncation for pseudohuber.
#include "window_form_common.hpp"

#include <laplace/distrib/pseudohuber.hpp>

using namespace window_form_test;

TEST_CASE("window form: pseudohuber") {
  constexpr double bound[3][6] = {{8, 13, 11, 8, 8, 8}, {8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}};
  compare_window_form<ld::pseudohuber_distrib>("pseudohuber", {{4, 0.3, 0.5}}, bound);
}
