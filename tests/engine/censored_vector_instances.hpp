// The row and outer passes of the censored multivariate laws of the engine tests, compiled once: declared extern here,
// instantiated in test_censored_inst_<law>[_<pass>].cpp. nvcc takes minutes, and gigabytes, on each.
#pragma once

#include "vector_instances.hpp"

#include <laplace/distrib/bernoulli.hpp>
#include <laplace/distrib/elliptical_copula.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/mv_censored.hpp>

namespace vector_test_inst {
using mixed_copula =
    laplace::distrib::elliptical_copula_distrib<laplace::distrib::mvgaussian1_distrib<laplace::pdmat::unstructured_corr_pdmat>,
                                                laplace::distrib::gaussian1_distrib, laplace::distrib::bernoulli_distrib>;
using censored_copula = laplace::distrib::mv_censored_distrib<mixed_copula>;
using censored_mvg1 = laplace::distrib::mv_censored_distrib<mvg1>;
using censored_mvg2 = laplace::distrib::mv_censored_distrib<mvg2>;
}  // namespace vector_test_inst

#define LAPLACE_TEST_CENSORED_VECTOR_ALL(EXT, D)           \
  LAPLACE_TEST_VECTOR_ROWS_Q(EXT, D, value)                \
  LAPLACE_TEST_VECTOR_ROWS_Q(EXT, D, gradient)             \
  LAPLACE_TEST_VECTOR_ROWS_Q(EXT, D, observed_information) \
  LAPLACE_TEST_VECTOR_ROWS_Q(EXT, D, expected_information) \
  LAPLACE_TEST_VECTOR_OUTER(EXT, D, 3)                     \
  LAPLACE_TEST_VECTOR_OUTER(EXT, D, 4)

LAPLACE_TEST_CENSORED_VECTOR_ALL(extern, vector_test_inst::censored_copula)
LAPLACE_TEST_CENSORED_VECTOR_ALL(extern, vector_test_inst::censored_mvg1)
LAPLACE_TEST_CENSORED_VECTOR_ALL(extern, vector_test_inst::censored_mvg2)

// the contracted third derivatives of the cubic correction; a censored copula has none
LAPLACE_TEST_VECTOR_CUMULANTS(extern, vector_test_inst::censored_mvg1, 4)
LAPLACE_TEST_VECTOR_CUMULANTS(extern, vector_test_inst::censored_mvg1, 5)
LAPLACE_TEST_VECTOR_CUMULANTS(extern, vector_test_inst::censored_mvg2, 4)
LAPLACE_TEST_VECTOR_CUMULANTS(extern, vector_test_inst::censored_mvg2, 5)
