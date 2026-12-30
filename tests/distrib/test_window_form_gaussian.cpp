// Windowed form against constant truncation for gaussian2, gaussian3, lognormal1 and lognormal2.
#include "window_form_common.hpp"

#include <laplace/distrib/gaussian2.hpp>
#include <laplace/distrib/gaussian3.hpp>
#include <laplace/distrib/lognormal1.hpp>
#include <laplace/distrib/lognormal2.hpp>

using namespace window_form_test;

TEST_CASE("window form: gaussian2") {
  constexpr double bound[3][6] = {{8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}};
  compare_window_form<ld::gaussian2_distrib>("gaussian2", {{0, 1}, {3, 0.2}, {-20, 9}}, bound);
}

TEST_CASE("window form: gaussian3") {
  constexpr double bound[3][6] = {{8, 8, 8, 9, 8, 8}, {8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}};
  compare_window_form<ld::gaussian3_distrib>("gaussian3", {{0, 1}, {3, 5}, {-20, 0.1}}, bound);
}

TEST_CASE("window form: lognormal1") {
  constexpr double bound[3][6] = {{8, 8, 10, 8, 8, 8}, {8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}};
  compare_window_form<ld::lognormal1_distrib>("lognormal1", {{0, 1}, {1.5, 0.1}, {-2, 2}}, bound);
}

TEST_CASE("window form: lognormal2") {
  constexpr double bound[3][6] = {{8, 8, 8, 8, 8, 8}, {8, 14, 8, 8, 32, 61}, {8, 8, 8, 8, 8, 8}};
  compare_window_form<ld::lognormal2_distrib>("lognormal2", {{1, 1}, {5, 0.4}, {0.2, 0.5}}, bound);
}
