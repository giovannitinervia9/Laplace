// Windowed form against constant truncation for exponential, chisq and weibull.
#include "window_form_common.hpp"

#include <laplace/distrib/chisq.hpp>
#include <laplace/distrib/exponential.hpp>
#include <laplace/distrib/weibull.hpp>

using namespace window_form_test;

TEST_CASE("window form: exponential") {
  constexpr double bound[3][6] = {{8, 10, 8, 9, 8, 13}, {8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}};
  compare_window_form<ld::exponential_distrib>("exponential", {{1}, {0.2}, {50}}, bound);
}

TEST_CASE("window form: chisq") {
  constexpr double bound[3][6] = {{8, 12, 8, 10, 21, 29}, {8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}};
  compare_window_form<ld::chisq_distrib>("chisq", {{1}, {4}, {30}}, bound);
}

TEST_CASE("window form: weibull") {
  constexpr double bound[3][6] = {{8, 9, 8, 8, 8, 11}, {8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}};
  compare_window_form<ld::weibull_distrib>("weibull", {{1, 1}, {3, 0.4}, {0.5, 2}}, bound);
}
