// Windowed form against constant truncation for bernoulli, binomial and geometric.
#include "window_form_common.hpp"

#include <laplace/distrib/bernoulli.hpp>
#include <laplace/distrib/binomial.hpp>
#include <laplace/distrib/geometric.hpp>

using namespace window_form_test;

TEST_CASE("window form: bernoulli") {
  constexpr double bound[3][6] = {{8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}};
  compare_window_form<ld::bernoulli_distrib>("bernoulli", {{0.4}, {0.05}, {0.9}}, bound);
}

TEST_CASE("window form: binomial") {
  constexpr double bound[3][6] = {{8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}};
  compare_window_form<ld::binomial_distrib>("binomial", {{0.4}, {0.05}, {0.9}}, bound, 12.0);
}

TEST_CASE("window form: geometric") {
  constexpr double bound[3][6] = {{8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8}};
  compare_window_form<ld::geometric_distrib>("geometric", {{2}, {0.3}, {30}}, bound);
}
