// The factor of the curvature in the coefficients, rebuilt from the entries that a fit keeps. Private to src/model.
#pragma once

#include "../fitted_model_data.hpp"

#include <laplace/sparse/sparse_ldlt.hpp>

#include <cstddef>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace laplace::model::detail_fit {

// P, the inverse of the information plus the curvature of the penalties on the integrated coefficients that are not at a
// kink nor of a component that has closed, and zero on the others. With break-points of each subject it is zero too where the
// fit keeps no curvature: a shared coefficient, whose covariance is with the numbers on the criterion, and the effects of a
// subject whose covariance matrix is singular.
class coefficient_curvature {
 public:
  // Throws a model_error (`not_applicable`) if the matrix has no factor, or if a sum of coefficients is at its kink.
  explicit coefficient_curvature(const fitted_model_data& fit);
  // P w
  std::vector<double> inverse_times(std::vector<double> w) const;
  // w' P w
  double quadratic_form(const std::map<int, double>& w);
  // the diagonal of P times `information`
  std::vector<double> degrees_of_freedom(const engine::symmetric_entries& information);

 private:
  std::vector<char> left_out_;
  bool has_selected_inverse_ = false;
  sparse::sparse_ldlt factor_;
};

// The weights on the coordinates of the engine that give coefficient j as coefficient_table() shows it.
std::vector<std::pair<std::size_t, double>> shown_weights(const fitted_model_data& fit, std::size_t j);

// The standard errors of coefficient_table(kind), by coordinate.
const std::vector<double>& coefficient_errors(const fitted_model_data& fit, covariance_kind kind);

// Whether the fit has what the uncertainty of the numbers on the criterion needs.
bool has_criterion_uncertainty(const fitted_model_data& fit);

// Whether the coefficient goes to infinity, as coefficient_table() says.
bool goes_to_infinity(const fitted_model_data& fit, std::size_t j);

// In these two a place above those of the coordinates is a number on the criterion, u[place - x.size()], as a coefficient of
// an equation of a hyperparameter: only with `with_criterion_uncertainty`.
// The standard errors of sums of coordinates: of P + J W J' for `with_criterion_uncertainty`; for `conditional` of P, with
// J W J' added where one of the coordinates is on the criterion.
std::vector<double> standard_errors(const fitted_model_data& fit, const std::vector<std::map<int, double>>& rows,
                                    covariance_kind kind);

// Their covariance matrix, in `out`, which has the place of the matrix filled with NaN: the diagonal is the square of
// standard_errors(), and a sum without one keeps NaN. For `conditional` J W J' counts between two sums that both have it.
void covariance_of_sums(const fitted_model_data& fit, const std::vector<std::map<int, double>>& rows, covariance_kind kind,
                        std::vector<double>& out);

// The table of term_sum_table() for terms of several equations, given as pairs of an equation and a term: the value is their
// sum, and its error is of the weights that they add to each coordinate, also when a term is there twice. With
// `whole_equation` they are all the terms of one: a constant can be alone, and no term outside the sum shares a part with it.
result_table sum_of_terms(const fitted_model_data& fit, const std::vector<std::pair<std::string, std::string>>& terms,
                          const data_table& grid, std::optional<covariance_kind> asked, bool whole_equation);

// The kind of the standard errors when `asked` is empty; refuses the joint one for break-points by subject.
covariance_kind error_kind(const fitted_model_data& fit, std::optional<covariance_kind> asked);

// What some terms of one equation add on each row of a grid, and the weights of that sum on the coordinates. `places`, `x`:
// of a break-point term with common places and of the coefficients, in place of those of the fit; `side`: of each
// break-point, -1 before it, 1 after it, 0 as the grid says. Null: those of the fit.
struct sum_weights {
  std::vector<double> estimate;
  std::vector<std::map<int, double>> rows;
};
sum_weights weights_of_terms(const fitted_model_data& fit, const std::string& equation,
                             const std::vector<std::string>& terms, const data_table& grid,
                             const std::vector<double>* places = nullptr, const std::vector<double>* x = nullptr,
                             const std::vector<int>* side = nullptr);

extern const char* const no_effect_covariance;  // why the effects of a subject on its break-points have no standard error

}  // namespace laplace::model::detail_fit
