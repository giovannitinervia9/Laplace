// What a fitted_model holds. Private to src/model: plain data, without a pointer into the engine and without the data of
// the user, so that it can be saved.
#pragma once

#include <laplace/engine/inner_curvature.hpp>
#include <laplace/model/compiled_forms.hpp>
#include <laplace/model/fitted_model.hpp>
#include <laplace/model/penalty_lowering.hpp>
#include <laplace/model/plain_lowering.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace laplace::model {

// The constant beside smooths that have no factor and no multiplier, in its equation or in a value that it reads, or the
// coefficient of a number with smooths that multiply it: the coefficient shown is the coordinate plus the sum of these
// numbers times the coefficients of the smooths, so that each curve has mean zero over the rows.
struct centred_intercept {
  int coordinate = 0;
  std::vector<std::pair<int, double>> means;  // a coefficient of a smooth, and the mean of its function
};

// What the laws of the rows used are compared with, in the order of the engine.
struct observed_rows {
  std::vector<double> response;           // by rows; the lower end of a censored one; that of a Box-Cox or Yeo-Johnson response transformed
  std::vector<double> upper;              // the upper end of each row; empty when no row is censored
  std::vector<double> window;             // by rows, the two ends, the bounds of the law included; empty when all are infinite
  std::vector<std::vector<double>> data;  // the data fields of the law, by field; of a multinomial the trials
};

struct fitted_model_data {
  model_description description;
  model_plan plan;
  result_table coefficients, hyperparameters, constants, rows;
  result_table subject_break_points, break_points;
  // Of the components given the responses: one table for a mixture; for latent classes that table and a second table, not
  // shown to the user, with the logarithms of the probabilities of the classes in each row given the earlier rows of its
  // level (absent in a fit saved before it existed); one table for each state_information, in its order, for hidden states;
  // empty without components.
  std::vector<result_table> probabilities;
  std::vector<lowering_decision> decisions;  // of the model, then of its penalties
  std::optional<selection_summary> selection;        // not set: no candidates
  result_table candidates, candidate_coefficients;  // empty without candidates
  fit_certificate certificate;
  fitted_criterion criterion;
  double conditional_log_likelihood = 0.0;

  // for what follows a fit, on the coordinates of the engine
  // What lower_new_rows() takes as `fitted`. The rows are not kept: of `spec` there are `response_dimension` and the first
  // response that is not missing, for each component, and `value_bases` is empty.
  lowered_model lowered;
  lowered_penalties penalties;
  compiled_form_request form_request;
  int response_dimension = 1;
  std::int64_t data_rows = 0;                         // of the user's table; those used are plan.rows
  double observation_count = 0.0;                     // the rows used, or the sum of their weights
  std::int64_t response_mark = 0;                     // equal for equal responses and weights of the rows used
  std::vector<double> x;                              // the coordinates
  std::vector<double> u;                              // the numbers on the criterion: hyperparameters, then coordinates
  std::vector<std::optional<coordinate_role>> roles;  // by coordinate; none: held
  // The coordinates in `u`, in increasing order. With break-points of each subject they are those that the subjects share,
  // also where the restricted likelihood integrates them: their covariance is then joint with the hyperparameters.
  std::vector<int> on_criterion;
  std::vector<char> at_kink;                          // by coordinate
  std::vector<char> closed;                           // by coordinate: those of a component that has closed
  std::vector<double> criterion_hessian;              // in `u`, by columns; empty when it was not computed
  std::vector<double> mode_derivative;                // of `x` in `u`, by columns; empty when absent or above 10^7 numbers;
                                                      // NaN for a subject whose effects have a singular covariance matrix
  // Of the log-likelihood. With break-points of each subject: for each subject the inverse of the covariance matrix of its
  // effects given its response, their law included, and nothing where that matrix is singular.
  engine::symmetric_entries information;
  engine::symmetric_entries penalty_curvature;
  std::vector<centred_intercept> centred;
  // For each smooth of `lowered`, curve after curve, the cross products of its design columns over the rows of the curve,
  // `columns` by `columns`. The columns are centred, except beside a numeric multiplier; empty for a smooth of a value.
  std::vector<std::vector<double>> smooth_products;
  // The standard errors of `coefficients` and of `constants` with the numbers on the criterion taken as known; the tables
  // have those with their uncertainty, except beside break-points.
  std::vector<double> conditional_errors, constant_conditional_errors;
  std::vector<double> criterion_covariance;      // the inverse of `criterion_hessian`, zero at a boundary; empty without a factor
  std::vector<std::vector<double>> link_values;  // on the rows used, by parameter; empty: the column of `rows`
  observed_rows observed;
  // directions of `u` along which the coefficients of equations of hyperparameters go to infinity;
  // `criterion_covariance` is right for the sums that they do not move
  std::vector<std::vector<double>> equation_ends;
};

// `conditional` or `with_criterion_uncertainty`, as a column `covariance` says it
std::string covariance_name(covariance_kind kind);

// Refuses what a fit with break-points does not have.
void refuse_break_points(const fitted_model_data& f, const std::string& what, const std::string& remedy = {});

}  // namespace laplace::model
