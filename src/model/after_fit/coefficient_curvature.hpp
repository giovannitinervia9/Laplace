// The factor of the curvature in the coefficients, rebuilt from the entries that a fit keeps. Private to src/model.
#pragma once

#include "../fitted_model_data.hpp"

#include <laplace/sparse/sparse_ldlt.hpp>

#include <vector>

namespace laplace::model::detail_fit {

// P, the inverse of the information plus the curvature of the penalties on the integrated coefficients that are not at a
// kink, and zero on the others.
class coefficient_curvature {
 public:
  // Throws a model_error (`not_applicable`) if the matrix has no factor, or if a sum of coefficients is at its kink.
  explicit coefficient_curvature(const fitted_model_data& fit);
  // P w
  std::vector<double> inverse_times(std::vector<double> w) const;

 private:
  std::vector<char> left_out_;
  sparse::sparse_ldlt factor_;
};

}  // namespace laplace::model::detail_fit
