// Windowed form against constant truncation for chisq.
#include "window_form_common.hpp"

#include <laplace/distrib/chisq.hpp>

using namespace window_form_test;

TEST_CASE("window form: chisq") {
  constexpr double bound[3][6] = {{8, 12, 8, 10, 21, 29}, {8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}};
  compare_window_form<ld::chisq_distrib>("chisq", {{1}, {4}, {30}}, bound);
}
