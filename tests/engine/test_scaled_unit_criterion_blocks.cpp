// The model of test_scaled_unit_criterion.cpp through the block kernel, in a unit of its own to
// keep the compile time down. block_route<Law> is Law under another type: no specialization of
// mv_unit_kernel matches it, so the engine takes the general kernel.
#include "scaled_unit_criterion.hpp"

#include <laplace/bijector/partial_corr.hpp>
#include <laplace/distrib/mvstudent_t1.hpp>
#include <laplace/pdmat/unit_diagonal_scaled.hpp>

namespace scaled_criterion_test {

template <class Law>
struct block_route : Law {
  block_route() = default;
  LAPLACE_HD explicit block_route(const Law& law) : Law(law) {}
};

evaluation scaled_student_through_blocks() {
  using structure = laplace::pdmat::unit_diagonal_scaled_pdmat<laplace::pdmat::unstructured_corr_pdmat>;
  using law = laplace::distrib::mvstudent_t1_distrib<structure>;
  using route = block_route<law>;
  static_assert(std::is_base_of_v<ld::mv_unit_block_kernel<route>, ld::mv_unit_kernel<route>>);
  return evaluate(route(law(structure(laplace::pdmat::unstructured_corr_pdmat(2)))),
      simulate(n_test_groups, true, test_seed), n_test_groups, true, {-0.7, 0.1, -1.0});
}

}  // namespace scaled_criterion_test
