// Windowed form against constant truncation for cauchy, gumbel and logistic.
#include "window_form_common.hpp"

#include <laplace/distrib/cauchy.hpp>
#include <laplace/distrib/gumbel.hpp>
#include <laplace/distrib/logistic.hpp>

using namespace window_form_test;

TEST_CASE("window form: cauchy") {
  constexpr double bound[3][6] = {{8, 8, 8, 8, 8, 8}, {8, 8, 10, 9, 10, 18}, {8, 8, 8, 8, 8, 8}};
  compare_window_form<ld::cauchy_distrib>("cauchy", {{0, 1}, {4, 0.3}, {-20, 5}}, bound);
}

TEST_CASE("window form: gumbel") {
  constexpr double bound[3][6] = {{8, 8, 9, 8, 8, 8}, {8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}};
  compare_window_form<ld::gumbel_distrib>("gumbel", {{0, 1}, {4, 0.3}, {-20, 5}}, bound);
}

TEST_CASE("window form: logistic") {
  constexpr double bound[3][6] = {{8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}};
  compare_window_form<ld::logistic_distrib>("logistic", {{0, 1}, {4, 0.3}, {-20, 5}}, bound);
}
