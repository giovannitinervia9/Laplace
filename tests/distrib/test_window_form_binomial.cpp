// Windowed form against constant truncation for binomial.
#include "window_form_common.hpp"

#include <laplace/distrib/binomial.hpp>

using namespace window_form_test;

TEST_CASE("window form: binomial") {
  constexpr double bound[3][6] = {{8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}};
  compare_window_form<ld::binomial_distrib>("binomial", {{0.4}, {0.05}, {0.9}}, bound, 12.0);
}
