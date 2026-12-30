// Windowed form against constant truncation for powerexp.
#include "window_form_common.hpp"

#include <laplace/distrib/powerexp.hpp>

using namespace window_form_test;

// The rows left out are those with y or a bound at mu, where the density has a kink.
TEST_CASE("window form: powerexp") {
  constexpr double bound[3][6] = {{8, 8, 8, 8, 9, 54}, {8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}};
  compare_window_form<ld::powerexp_distrib>("powerexp", {{0, 1, 0.8}, {4, 0.3, 1.5}, {-20, 5, 2.5}}, bound, 0.0,
                                              {2, 0, 3});
}
