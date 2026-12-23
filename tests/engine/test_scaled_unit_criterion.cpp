// Marginal criterion of a Student t with standard deviations and a correlation (D R D): the
// unit kernel against the block kernel.
#include "scaled_unit_criterion.hpp"

#include <laplace/bijector/partial_corr.hpp>
#include <laplace/distrib/mvstudent_t1.hpp>
#include <laplace/pdmat/unit_diagonal_scaled.hpp>

namespace sct = scaled_criterion_test;

TEST_CASE("engine mv_unit scaled: marginal criterion of a Student t") {
  using structure = laplace::pdmat::unit_diagonal_scaled_pdmat<laplace::pdmat::unstructured_corr_pdmat>;
  using law = laplace::distrib::mvstudent_t1_distrib<structure>;
  static_assert(!std::is_base_of_v<laplace::distrib::mv_unit_block_kernel<law>, laplace::distrib::mv_unit_kernel<law>>);
  const sct::evaluation k = sct::evaluate(law(structure(laplace::pdmat::unstructured_corr_pdmat(2))),
      sct::simulate(sct::n_test_groups, true, sct::test_seed), sct::n_test_groups, true, {-0.7, 0.1, -1.0});
  const sct::evaluation b = sct::scaled_student_through_blocks();
  const double ev = sct::relative_difference(k.value, b.value);
  const double eg = sct::relative_difference(k.gradient, b.gradient);
  const double eh = sct::relative_difference(k.hessian, b.hessian);
  MESSAGE("criterion, kernel against blocks: value ", ev, ", gradient ", eg, ", Hessian ", eh);
  CHECK(ev <= 1e-13);
  CHECK(eg <= 1e-13);
  CHECK(eh <= 1e-13);
}
