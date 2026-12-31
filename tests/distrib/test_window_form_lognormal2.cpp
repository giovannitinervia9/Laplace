// Windowed form against constant truncation for lognormal2.
#include "window_form_common.hpp"

#include <laplace/distrib/lognormal2.hpp>

using namespace window_form_test;

TEST_CASE("window form: lognormal2") {
  constexpr double bound[3][6] = {{8, 8, 8, 8, 8, 8}, {8, 14, 8, 8, 32, 61}, {8, 8, 8, 8, 8, 8}};
  compare_window_form<ld::lognormal2_distrib>("lognormal2", {{1, 1}, {5, 0.4}, {0.2, 0.5}}, bound);
}
