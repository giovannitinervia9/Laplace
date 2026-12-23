// Reference cases of unit_diagonal_inverse_pdmat (include/laplace/pdmat/unit_diagonal_inverse.hpp) over
// an unstructured correlation matrix. One structure per file: nvcc takes minutes on each.
#include <doctest/doctest.h>

#include <laplace/pdmat/unstructured.hpp>
#include <laplace/pdmat/unit_diagonal_inverse.hpp>

#include "correlation_reference.hpp"

namespace lp = laplace::pdmat;

TEST_CASE("correlation structures: unit_diagonal_inverse reference cases, unstructured") {
  // about twice the errors measured with gcc, or 1.5 times those of the CUDA build where these are larger;
  // rows M, M^-1, L, log det, columns orders 0 to 6

  const lp::unit_diagonal_inverse_pdmat<lp::unstructured_corr_pdmat> inv_corr(lp::unstructured_corr_pdmat(3));
  const double bound_inv_corr[4][7] = {{4, 5.7, 7.5, 14, 23, 28, 54},
      {4, 4, 12, 57, 440, 2000, 3600},
      {4, 4, 4.1, 11, 39, 160, 760},
      {5.8, 4, 4, 27, 83, 65, 660}};
  laplace_test_corr::check_case("inv_corr", inv_corr, bound_inv_corr);
}
