// The Gaussian copulas with two binary components and with two counts, and their row passes, compiled once: declared
// extern here, instantiated in test_copula_inst_<binary|count>_<...>.cpp.
#pragma once

#include "copula_instances.hpp"

#include <laplace/distrib/bernoulli.hpp>
#include <laplace/distrib/poisson.hpp>

namespace copula_test_inst {
using binary_copula =
    laplace::distrib::elliptical_copula_distrib<laplace::distrib::mvgaussian1_distrib<corr>, laplace::distrib::bernoulli_distrib>;
using count_copula =
    laplace::distrib::elliptical_copula_distrib<laplace::distrib::mvgaussian1_distrib<corr>, laplace::distrib::poisson_distrib>;
}  // namespace copula_test_inst

#define LAPLACE_TEST_COPULA_ROWS(EXT, D)                   \
  LAPLACE_TEST_COPULA_ROWS_Q(EXT, D, value)                \
  LAPLACE_TEST_COPULA_ROWS_Q(EXT, D, gradient)             \
  LAPLACE_TEST_COPULA_ROWS_Q(EXT, D, observed_information) \
  LAPLACE_TEST_COPULA_ROWS_Q(EXT, D, expected_information)

LAPLACE_TEST_COPULA_ROWS(extern, copula_test_inst::binary_copula)
LAPLACE_TEST_COPULA_ROWS(extern, copula_test_inst::count_copula)
