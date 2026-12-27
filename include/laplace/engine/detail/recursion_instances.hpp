// The passes of a recursion for a law D at E linear predictors, as declarations (EXT = extern) or explicit
// instantiations (EXT empty), so that a program can compile them in several translation units: S the scalar route (gas,
// regime2), V the vector route (gas_pq, gas_joint, regime). D must be a name without commas.
#pragma once

#include <laplace/engine/outer_rows.hpp>
#include <laplace/engine/row_kernels.hpp>

#define LAPLACE_RECURSION_INNER_S(EXT, D, E)                                                         \
  EXT template void laplace::engine::detail_recursion::assemble_recursive_at<D, E>(                  \
      const laplace::engine::row_model&, const D&, const laplace::engine::detail_recursion::xview&,  \
      laplace::engine::row_quantity, const laplace::engine::row_model_view::dview&);

#define LAPLACE_RECURSION_INNER_V(EXT, D, E)                                                         \
  EXT template void laplace::engine::detail_recursion::assemble_recursive_vector_at<D, E>(           \
      const laplace::engine::row_model&, const D&, const laplace::engine::detail_recursion::xview&,  \
      laplace::engine::row_quantity, const laplace::engine::row_model_view::dview&);

#define LAPLACE_RECURSION_OUTER_S(EXT, D, E)                                                         \
  EXT template void laplace::engine::detail_recursion::outer_recursive_at<D, E>(                     \
      const laplace::engine::row_model&, const D&, const laplace::engine::detail_recursion::xview&,  \
      const Kokkos::View<const double*, laplace::engine::row_model_view::mem>&,                      \
      const laplace::engine::outer_matrix_view&, int, const laplace::engine::row_model_view::dview&);

#define LAPLACE_RECURSION_OUTER_V(EXT, D, E)                                                         \
  EXT template void laplace::engine::detail_recursion::vector_outer_recursive_at<D, E>(              \
      const laplace::engine::row_model&, const D&, const laplace::engine::detail_recursion::xview&,  \
      const Kokkos::View<const double*, laplace::engine::row_model_view::mem>&,                      \
      const laplace::engine::outer_matrix_view&, int, const laplace::engine::row_model_view::dview&);
