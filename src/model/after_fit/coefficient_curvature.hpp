// The factor of the curvature in the coefficients, rebuilt from the entries that a fit keeps. Private to src/model.
#pragma once

#include "../fitted_model_data.hpp"

#include <laplace/sparse/sparse_ldlt.hpp>

#include <cstddef>
#include <map>
#include <utility>
#include <vector>

namespace laplace::model::detail_fit {

// P, the inverse of the information plus the curvature of the penalties on the integrated coefficients that are not at a
// kink nor of a component that has closed, and zero on the others.
class coefficient_curvature {
 public:
  // Throws a model_error (`not_applicable`) if the matrix has no factor, or if a sum of coefficients is at its kink.
  explicit coefficient_curvature(const fitted_model_data& fit);
  // P w
  std::vector<double> inverse_times(std::vector<double> w) const;
  // the diagonal of P times `information`
  std::vector<double> degrees_of_freedom(const engine::symmetric_entries& information);

 private:
  std::vector<char> left_out_;
  sparse::sparse_ldlt factor_;
};

// The weights on the coordinates of the engine that give coefficient j as coefficient_table() shows it.
std::vector<std::pair<std::size_t, double>> shown_weights(const fitted_model_data& fit, std::size_t j);

// The standard errors, by the rule of coefficient_table(): given the numbers on the criterion, with their uncertainty
// added where one of the coefficients is among them.
std::vector<double> standard_errors(const fitted_model_data& fit, const std::vector<std::map<int, double>>& rows);

}  // namespace laplace::model::detail_fit
