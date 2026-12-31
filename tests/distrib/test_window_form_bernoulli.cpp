// Windowed form against constant truncation for bernoulli.
#include "window_form_common.hpp"

#include <laplace/distrib/bernoulli.hpp>

using namespace window_form_test;

TEST_CASE("window form: bernoulli") {
  constexpr double bound[3][6] = {{8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}};
  compare_window_form<ld::bernoulli_distrib>("bernoulli", {{0.4}, {0.05}, {0.9}}, bound);
}
