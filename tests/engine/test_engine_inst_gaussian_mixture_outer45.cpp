// The row kernels of mixture_test::gaussian_mixture: outer orders 4 and 5 with the observed information, compiled once
// for the engine tests (engine_instances.hpp). Order 4 with the expected one is not compiled: no test runs it, and it
// takes nvcc half an hour (latent_class_common.hpp).
#include "mixture_common.hpp"

#include <stdexcept>

LAPLACE_TEST_ENGINE_OUTER_AT(, mixture_test::gaussian_mixture, 4, observed, false)
LAPLACE_TEST_ENGINE_OUTER5(, mixture_test::gaussian_mixture, false)

template <>
void laplace::engine::assemble_outer_rows<mixture_test::gaussian_mixture, 4,
                                          laplace::engine::marginal_determinant_information::expected, false, false>(
    const laplace::engine::row_model_view&, const mixture_test::gaussian_mixture&,
    const Kokkos::View<const double*, laplace::engine::row_model_view::mem>&,
    const laplace::engine::outer_information_view&, const laplace::engine::outer_matrix_view&, int,
    const laplace::engine::row_model_view::dview&, int,
    const Kokkos::View<const double*, laplace::engine::row_model_view::mem>&) {
  throw std::logic_error("engine tests: the outer pass of order 4 with the expected information is not compiled for this law");
}
