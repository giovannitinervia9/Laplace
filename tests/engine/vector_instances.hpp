// The row and outer passes of the multivariate distribs of the engine tests, compiled once: declared extern here,
// instantiated in test_vector_inst_<distrib>.cpp (the scalar distribs: engine_instances.hpp).
#pragma once

#include <laplace/bijector/log_cholesky.hpp>
#include <laplace/distrib/multinomial.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/distrib/mvgaussian2.hpp>
#include <laplace/distrib/mvstudent_t1.hpp>
#include <laplace/engine/outer_rows.hpp>
#include <laplace/engine/row_kernels.hpp>
#include <laplace/pdmat/unstructured.hpp>

namespace vector_test_inst {
using log_chol = laplace::pdmat::unstructured_pdmat<laplace::bijector::log_cholesky_bijector>;
using mvg1 = laplace::distrib::mvgaussian1_distrib<log_chol>;
using mvg2 = laplace::distrib::mvgaussian2_distrib<log_chol>;
using mvt1 = laplace::distrib::mvstudent_t1_distrib<log_chol>;
}  // namespace vector_test_inst

#define LAPLACE_TEST_VECTOR_ROWS_Q(EXT, D, Q)                                                        \
  EXT template void laplace::engine::assemble_vector_rows<D, laplace::engine::row_quantity::Q>(      \
      const laplace::engine::row_model_view&, const D&,                                              \
      const Kokkos::View<const double*, laplace::engine::row_model_view::mem>&,                      \
      const laplace::engine::row_model_view::dview&);

#define LAPLACE_TEST_VECTOR_OUTER(EXT, D, O)                                                         \
  EXT template void laplace::engine::assemble_vector_outer_rows<D, O>(                               \
      const laplace::engine::row_model_view&, const D&,                                              \
      const Kokkos::View<const double*, laplace::engine::row_model_view::mem>&,                      \
      const laplace::engine::outer_information_view&, const laplace::engine::outer_matrix_view&, int, \
      const laplace::engine::row_model_view::dview&);

#define LAPLACE_TEST_VECTOR_CUMULANTS(EXT, D, O)                                                     \
  EXT template void laplace::engine::assemble_vector_cumulant_rows<D, O>(                            \
      const laplace::engine::row_model_view&, const D&,                                              \
      const Kokkos::View<const double*, laplace::engine::row_model_view::mem>&,                      \
      const laplace::engine::outer_information_view&, const laplace::engine::outer_matrix_view&, int, \
      int, const Kokkos::View<const double*, laplace::engine::row_model_view::mem>&,                 \
      const laplace::engine::row_model_view::dview&);

// every pass of D
#define LAPLACE_TEST_VECTOR_ALL(EXT, D)                    \
  LAPLACE_TEST_VECTOR_ROWS_Q(EXT, D, value)                \
  LAPLACE_TEST_VECTOR_ROWS_Q(EXT, D, gradient)             \
  LAPLACE_TEST_VECTOR_ROWS_Q(EXT, D, observed_information) \
  LAPLACE_TEST_VECTOR_ROWS_Q(EXT, D, expected_information) \
  LAPLACE_TEST_VECTOR_OUTER(EXT, D, 3)                     \
  LAPLACE_TEST_VECTOR_OUTER(EXT, D, 4)                     \
  LAPLACE_TEST_VECTOR_CUMULANTS(EXT, D, 4)                 \
  LAPLACE_TEST_VECTOR_CUMULANTS(EXT, D, 5)

LAPLACE_TEST_VECTOR_ALL(extern, vector_test_inst::mvg1)
LAPLACE_TEST_VECTOR_ALL(extern, vector_test_inst::mvg2)
LAPLACE_TEST_VECTOR_ALL(extern, vector_test_inst::mvt1)
LAPLACE_TEST_VECTOR_ALL(extern, laplace::distrib::multinomial_distrib)
