// The Gaussian whose precision is a weighted sum of given matrices.
#include "penalty_units.hpp"

#include <laplace/pdmat/weighted_sum.hpp>
#include <laplace/penalty/distrib_penalty.hpp>

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace laplace::model::detail_block {

penalty_pointer quadratic_penalty(const std::vector<block_matrix>& matrices) {
  using host_view = Kokkos::View<double**, Kokkos::LayoutLeft, Kokkos::HostSpace>;
  using law = distrib::mvgaussian2_distrib<pdmat::weighted_sum_psdmat>;
  std::vector<host_view> views;
  for (const block_matrix& m : matrices) {
    double top = 0.0;
    for (const double v : m.entries) top = std::fmax(top, std::fabs(v));
    host_view view("block matrix", static_cast<std::size_t>(m.size), static_cast<std::size_t>(m.size));
    for (int i = 0; i < m.size; ++i)
      for (int j = 0; j < m.size; ++j) {
        const double v = m.entries[static_cast<std::size_t>(i * m.size + j)];
        const double mirrored = m.entries[static_cast<std::size_t>(j * m.size + i)];
        // a product of matrices is symmetric up to rounding; the structure reads one triangle
        if (!(std::fabs(v - mirrored) <= 1e-10 * top))
          throw model_error(model_error_code::invalid_number, {},
                            "a matrix of the law of a block is not symmetric: rows " + std::to_string(i + 1) + " and " +
                                std::to_string(j + 1));
        view(static_cast<std::size_t>(i), static_cast<std::size_t>(j)) = v;
      }
    views.push_back(view);
  }
  try {
    // the views share the ownership of the matrices
    return std::make_shared<engine::penalty_evaluator_of<penalty::distrib_penalty<law>>>(
        penalty::distrib_penalty<law>(law(pdmat::weighted_sum_psdmat(views))));
  } catch (const std::invalid_argument& error) {
    throw model_error(model_error_code::invalid_number, {},
                      std::string("a matrix of the law of a block cannot be a precision: ") + error.what());
  }
}

}  // namespace laplace::model::detail_block
