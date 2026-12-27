// The row and outer passes of elliptical_copula_distrib and the matching scaled
// multivariate Gaussian, compiled once: declared extern here, instantiated in
// test_copula_inst.cpp and test_copula_inst_<gradient|observed|outer3|outer4|gaussian>.cpp.
#pragma once

#include <laplace/distrib/elliptical_copula.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/distrib/weibull.hpp>
#include <laplace/engine/outer_rows.hpp>
#include <laplace/engine/row_kernels.hpp>
#include <laplace/pdmat/unit_diagonal_scaled.hpp>
#include <laplace/pdmat/unstructured.hpp>

namespace copula_test_inst {
using corr = laplace::pdmat::unstructured_corr_pdmat;
using copula_law = laplace::distrib::elliptical_copula_distrib<
    laplace::distrib::mvgaussian1_distrib<corr>,
    laplace::distrib::gaussian1_distrib,
    laplace::distrib::gamma1_distrib,
    laplace::distrib::weibull_distrib>;
using scaled_gaussian = laplace::distrib::mvgaussian1_distrib<laplace::pdmat::unit_diagonal_scaled_pdmat<corr>>;
}  // namespace copula_test_inst

#define LAPLACE_TEST_COPULA_ROWS_Q(EXT, D, Q)                                                        \
  EXT template void laplace::engine::assemble_vector_rows<D, laplace::engine::row_quantity::Q>(      \
      const laplace::engine::row_model_view&, const D&,                                              \
      const Kokkos::View<const double*, laplace::engine::row_model_view::mem>&,                      \
      const laplace::engine::row_model_view::dview&);

#define LAPLACE_TEST_COPULA_OUTER(EXT, D, O)                                                         \
  EXT template void laplace::engine::assemble_vector_outer_rows<D, O>(                               \
      const laplace::engine::row_model_view&, const D&,                                              \
      const Kokkos::View<const double*, laplace::engine::row_model_view::mem>&,                      \
      const laplace::engine::outer_information_view&, const laplace::engine::outer_matrix_view&, int, \
      const laplace::engine::row_model_view::dview&);

#define LAPLACE_TEST_COPULA_ALL(EXT, D)                    \
  LAPLACE_TEST_COPULA_ROWS_Q(EXT, D, value)                \
  LAPLACE_TEST_COPULA_ROWS_Q(EXT, D, gradient)             \
  LAPLACE_TEST_COPULA_ROWS_Q(EXT, D, observed_information) \
  LAPLACE_TEST_COPULA_ROWS_Q(EXT, D, expected_information) \
  LAPLACE_TEST_COPULA_OUTER(EXT, D, 3)                     \
  LAPLACE_TEST_COPULA_OUTER(EXT, D, 4)

LAPLACE_TEST_COPULA_ALL(extern, copula_test_inst::copula_law)
LAPLACE_TEST_COPULA_ALL(extern, copula_test_inst::scaled_gaussian)
