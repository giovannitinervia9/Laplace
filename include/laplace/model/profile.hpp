// The profile of the criterion of a fit along one of its numbers, and the interval that it gives.
#pragma once

#include <string>

#include <laplace/model/data_table.hpp>
#include <laplace/model/fit.hpp>
#include <laplace/model/fitted_model.hpp>
#include <laplace/model/result_table.hpp>

namespace laplace::model {

/// \ingroup model_fits
/// \brief The number that profile() moves, by the names that the tables of the fit print.
///
/// With `term` and `name`: a hyperparameter, whose name follows the part of its term when it has one, as in
/// `group[a], lambda`; or a coefficient, by its label. With `equation` alone: the parameter of the law
/// of that name, when it is a row of fitted_model::constant_parameter_table(). A probability of two components or two hidden
/// states is one number, whose `free_value` is its logit; with more of them it is refused.
struct fitted_quantity {
  std::string equation;  ///< the equation; empty for a block
  std::string term;      ///< the identifier of the term, or the name of the block
  std::string name;      ///< the hyperparameter, or the label of the coefficient
};

/// \ingroup model_fits
/// \brief How profile() works.
struct profile_request {
  double level = 0.95;        ///< of the interval, between 0 and 1
  int points = 21;            ///< at how many places the profile is computed between the ends, besides those of the search
  int iteration_budget = 50;  ///< the steps of the search over the other numbers, at each place
};

/// \ingroup model_fits
/// \brief What profile() returns.
struct fitted_profile {
  /// \brief The profile, one row for each place, in increasing order of `free_value`.
  ///
  /// Columns: `value`, on the natural scale, a coefficient with the sign of the description; `free_value`; `criterion`, its
  /// minimum over the other numbers (of a fit by penalized likelihood: minus the log-likelihood plus the penalties);
  /// `criterion_difference` from the estimate; `signed_root`, the square root of twice the difference with the sign of the
  /// side; and `state`: `estimated`, `below_the_fit` or `not_converged`.
  result_table points;
  /// \brief The interval, one row.
  ///
  /// Columns: `estimate`, `lower` and `upper`, on the natural scale; `lower_state` and `upper_state`: `found`;
  /// `domain_end`, when the criterion stays below the bound up to the end of the domain, which is then the end of the
  /// interval; `not_found`, after 40 places; `no_fit_beyond`, when beyond the last place no search over the other numbers
  /// reaches a minimum; or `below_the_fit`, when the criterion is lower there than at the estimate, so that the fit did
  /// not reach its minimum. The last three have the end NaN; with a place `below_the_fit` both ends are NaN.
  result_table interval;
};

/// \ingroup model_fits
/// \brief The minimum of the criterion over its other numbers, along one of them, and an interval from it.
///
/// The interval holds the values at which twice the difference of the criterion from the estimate is at most the quantile
/// `level` of a chi-square law with one degree of freedom. It does not depend on the scale of the number. Each place needs
/// a search over the other numbers.
///
/// With a marginal criterion the number is a hyperparameter or a coefficient on the criterion. A fit by penalized likelihood
/// has the coefficients alone. Without penalties its profile is that of the likelihood, and the interval that of the
/// likelihood ratio. With penalties it is the profile of the penalized likelihood, which is no likelihood ratio.
///
/// Beside break-points at places common to all the rows the places are searched again at every value that the profile tries,
/// so a profile takes as many searches as it takes places. The place of a break-point itself has no profile.
/// \param fit A fit that reached an estimate.
/// \param data The data of the fit, which it does not keep.
/// \param coordinate The number to move.
/// \param request The options.
/// \param progress Called after each place, with the number of places so far as its iteration.
/// \throw laplace::model::model_error With code `unknown_name` for a number that the criterion does not have;
///   `not_applicable` for a coefficient that the marginal criterion integrates, a coefficient shown with the means of the
///   smooths beside it, a model whose penalty has kinks when the fit is by penalized likelihood, a model with break-points of
///   each subject, the place of a break-point common to all the rows, a fit without an estimate, and data that are not those
///   of the fit; `invalid_number` for a level or a count out of range.
fitted_profile profile(const fitted_model& fit, const data_table& data, const fitted_quantity& coordinate,
                       const profile_request& request = {}, const fit_progress_callback& progress = {});

}  // namespace laplace::model
