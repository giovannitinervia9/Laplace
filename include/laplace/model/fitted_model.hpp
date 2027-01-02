// The result of a fit: the tables of the estimates, the certificate that says what the fit reached, the likelihood and the
// criterion. The header reads the standard library and laplace/model/ only.
#pragma once

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <laplace/engine/interval_request.hpp>
#include <laplace/model/description.hpp>
#include <laplace/model/lowering_decision.hpp>
#include <laplace/model/model_plan.hpp>
#include <laplace/model/prediction_request.hpp>
#include <laplace/model/result_table.hpp>

namespace laplace::model {

/// \ingroup model_fits
/// \brief What a fit reached.
enum class certificate_state {
  converged,      ///< a minimum of what the fit minimizes
  boundary,       ///< as `converged`, with coordinates whose estimate is at the end of their domain
  not_converged,  ///< the search ended before a minimum
  unknown         ///< the search ended well, and a check of the point could not be made or failed
};

/// \ingroup model_fits
/// \brief One search: over the criterion, or over the coefficients.
struct search_summary {
  std::string status;                                              ///< how the optimizer ended, such as `converged` or `iteration_budget`
  double value = std::numeric_limits<double>::quiet_NaN();         ///< the function minimized, at the end
  double decrement = std::numeric_limits<double>::quiet_NaN();     ///< the decrease that one more step predicts, in units of the log-likelihood
  double tolerance = std::numeric_limits<double>::quiet_NaN();     ///< what the decrement was compared with
  long iterations = 0;                                             ///< the iterations; of the coefficients under a criterion: of all their searches
  long value_evaluations = 0;                                      ///< evaluations of the function
  long gradient_evaluations = 0;                                   ///< evaluations of its gradient
  long curvature_evaluations = 0;                                  ///< evaluations of its second derivative
};

/// \ingroup model_fits
/// \brief The factor of a symmetric matrix.
struct curvature_summary {
  bool positive_definite = false;                                      ///< whether the matrix has a factor
  double smallest_pivot = std::numeric_limits<double>::quiet_NaN();    ///< the smallest pivot
  double largest_pivot = std::numeric_limits<double>::quiet_NaN();     ///< the largest pivot
};

/// \ingroup model_fits
/// \brief The kind of a certificate_event.
enum class certificate_event_kind {
  fallback,          ///< a step or a number came from the second choice of a method
  inexact_integral,  ///< an integral was approximated beyond the Laplace approximation
  failed_evaluation,  ///< the criterion had no value at a point that the search tried
  end_of_candidates,  ///< the value chosen for a strength is the first or the last of its candidates
  flat_start,         ///< the criterion does not change around a start that the user gave
  points_left_out     ///< candidates of a strength that the choice could not compare
};

/// \ingroup model_fits
/// \brief Something that happened during a fit and that its result does not show.
struct certificate_event {
  certificate_event_kind kind = certificate_event_kind::fallback;  ///< the kind
  std::string name;                                                ///< a name that does not change between versions
  long count = 0;                                                  ///< how many times
  std::string text;                                                ///< a sentence
};

/// \ingroup model_fits
/// \brief A number whose estimate is at the end of its domain: one on the criterion, or, with components, one that says that
/// a component has closed.
///
/// With components, `name` is `expected_units` for a component without rows, `probability` for a constant move that never
/// happens, and `spread` for a component on one value of the response; see \ref model_fits.
struct boundary_coordinate {
  std::string owner;                                        ///< the equation and the term, or the block, or the component
  std::string name;                                         ///< the hyperparameter, or the label of the coefficient
  double value = std::numeric_limits<double>::quiet_NaN();  ///< where the search stopped, on the natural scale
  /// 1 or -1: where the criterion no longer changes, on the free scale; 0: not known (break-points), or left at 0 beside an effect that is 0.
  int direction = 0;
};

/// \ingroup model_fits
/// \brief How the effects of the subjects of a model with break-points were integrated out, and how well.
struct break_point_integration {
  bool merged_histories = false;    ///< by merged histories, a quadrature; `false`: by weighted points
  std::string no_histories;         ///< why the merged histories were not used; empty when they were
  int points = 0;                   ///< points of each subject at the end; the normals of a history for merged histories
  /// The largest move of an estimate when it was estimated again with other points, in standard errors; infinite when none.
  double numerical_error = std::numeric_limits<double>::quiet_NaN();
  /// The standard error of the log-likelihood that comes from the points.
  double log_likelihood_error = std::numeric_limits<double>::quiet_NaN();
  std::vector<std::string> few_points;  ///< the subjects with too few effective points, whose log-likelihood may be wrong
  /// The error of the Laplace approximation of the restricted log-likelihood, estimated by random draws of the integrated
  /// coefficients; NaN by maximum likelihood, as the two numbers below.
  double laplace_error = std::numeric_limits<double>::quiet_NaN();
  double laplace_error_deviation = std::numeric_limits<double>::quiet_NaN();  ///< the standard error of `laplace_error`
  double laplace_effective_share = std::numeric_limits<double>::quiet_NaN();  ///< the effective share of those draws
};

/// \ingroup model_fits
/// \brief How the places of break-points common to all the rows were searched.
///
/// `status` is `converged`; `at_limit`, a place that cannot go further without leaving too few values of its column on one
/// side; `not_located`, the data do not say where a change of slope is; `not_settled`; `fit_failed`; or `stopped`.
struct common_break_point_search {
  std::string status;                ///< how the search ended
  int rounds = 0;                    ///< times that the places were searched with the numbers on the criterion as they were
  long fits = 0;                     ///< fits of the coefficients, with those numbers fixed
  long criterion_fits = 0;           ///< fits of the marginal criterion, with the places fixed
  long scans = 0;                    ///< times that every place was compared through the score of the change
  std::vector<int> places_tried;     ///< by term: the different places fitted when a place was last compared with the others
  std::vector<int> places_possible;  ///< by term: the places that there are, one between any two values of the column that leaves enough values
  bool by_scores = true;             ///< the places to fit were chosen by the score and the loss of each; `false`: each was fitted
};

/// \ingroup model_fits
/// \brief How well the points of adaptive_quadrature integrate the effects, at the estimates.
struct quadrature_check {
  int points = 0;        ///< points of each effect in the fit
  int check_points = 0;  ///< points of each effect in the check: twice as many and one more
  /// The logarithm of the likelihood with the points of the check less that with those of the fit; infinite when either has no value.
  double change = std::numeric_limits<double>::quiet_NaN();
};

/// \ingroup model_fits
/// \brief What a fit reached, and how.
///
/// It is about the point where the fit ended: another point may be better.
struct fit_certificate {
  certificate_state state = certificate_state::unknown;  ///< what the fit reached
  std::string reason;                                    ///< why, in a sentence; empty with `reason_code` `estimate_at_infinity`
  /// The cause that decides the state, a code (\ref model_error_codes). With `estimate_at_infinity` the state is `converged`
  /// and `reason` is empty.
  std::string reason_code;
  bool stopped_by_request = false;                       ///< the callback of fit() asked to stop
  fit_route route = fit_route::marginal_criterion;       ///< what the fit maximized
  std::optional<search_summary> criterion_search;        ///< the search over the criterion; not set: nothing is on it
  /// The search over the coefficients, at the estimate; empty with a break-point term, where the effects are integrated.
  search_summary coefficient_search;
  /// The searches over the coefficients of an optimizer chosen with `fit_options::inner_optimizer`, after which Newton went on:
  /// their iterations, and `converged` only when all of them did. Their evaluations are among those of `coefficient_search`.
  /// Not set: Newton alone.
  std::optional<search_summary> first_coefficient_search;
  curvature_summary coefficient_curvature;               ///< the second derivative of what that search minimizes
  std::optional<curvature_summary> determinant_curvature;  ///< the matrix whose determinant the criterion has
  std::optional<curvature_summary> criterion_curvature;  ///< the second derivative of the criterion, without the coordinates of `boundary`
  std::vector<boundary_coordinate> boundary;             ///< the estimates at the end of their domain
  std::vector<std::string> coefficients_at_kink;         ///< the coefficients, or sums of coefficients, that sit at the kink of their penalty
  std::optional<break_point_integration> break_points;   ///< set for a model with break-points of each subject
  std::optional<common_break_point_search> common_break_points;  ///< set for a model with break-points at places common to all the rows
  std::optional<quadrature_check> integral;              ///< set for a fit with adaptive_quadrature
  std::vector<certificate_event> events;                 ///< what happened on the way
  int starts_tried = 1;                                  ///< the number of starting points at which the function was computed
  double elapsed_seconds = 0.0;                          ///< the time of fit()
};

/// \ingroup model_fits
/// \brief Which likelihood a number is.
enum class likelihood_kind {
  conditional,        ///< of the response, given every coefficient at its estimate
  marginal,           ///< with the integrated coefficients integrated out by the Laplace approximation
  marginal_numerical  ///< with the effects of the subjects or of the groups integrated out by points, without the Laplace approximation
};

/// \ingroup model_fits
/// \brief The logarithm of a likelihood.
struct fitted_likelihood {
  likelihood_kind kind = likelihood_kind::conditional;  ///< which one
  double value = std::numeric_limits<double>::quiet_NaN();  ///< its logarithm
};

/// \ingroup model_fits
/// \brief The function that a fit minimizes.
enum class criterion_kind {
  penalized_likelihood,  ///< minus the log-likelihood plus the penalties
  laplace_marginal,      ///< minus the logarithm of the marginal likelihood by the Laplace approximation
  marginal_likelihood,   ///< minus the logarithm of the likelihood with the effects of the subjects integrated out numerically
  /// `marginal_likelihood` with the coefficients that feed the location integrated too, by the Laplace approximation
  restricted_likelihood
};

/// \ingroup model_fits
/// \brief The value of the function that the fit minimized, with every option that changes it.
struct fitted_criterion {
  criterion_kind kind = criterion_kind::laplace_marginal;   ///< which function
  double value = std::numeric_limits<double>::quiet_NaN();  ///< its value: a smaller one is better
  /// What the logarithm of the restricted likelihood has more than minus `value`: the part of a smooth without a penalty, when it is
  /// integrated, is then measured by its curve over the rows and not by the coefficients of the basis. Zero without such a part.
  double free_part_constant = 0.0;
  planned_options options;                                  ///< the options; what the library chose is written in them
};

/// \ingroup model_fits
/// \brief How a value was chosen among candidates.
struct selection_summary {
  selection_rule rule;          ///< the rule
  int chosen_row = -1;          ///< the row of fitted_model::selection_table() that was chosen, from zero
  bool at_end_of_grid = false;  ///< a strength has the strongest or the weakest candidate: a better one may lie beyond it
  int fits = 0;                 ///< the fits made
  std::uint64_t seed = 0;       ///< of the parts of the data in a cross-validation
};

/// \ingroup model_fits
/// \brief Which responses of its series the probability of a hidden state takes as known.
enum class state_information {
  whole_series,  ///< all of them
  rows_so_far,   ///< those up to the row, the row included
  earlier_rows   ///< those before the row
};

/// \ingroup model_after_fit
/// \brief What fitted_model::correlation_table() adds to the correlations.
struct correlation_request {
  /// the level and the covariances of the intervals; only `wald_statistic` with `wald_reference::chi_squared`
  engine::interval_request interval{};
  bool standard_deviations = false;  ///< whether the standard deviations of the coefficients have rows too
};

struct fitted_model_data;

/// \ingroup model_fits
/// \brief A fitted model, as fit() returns it.
///
/// Copies share the same constant numbers. Of the data it holds the response of the first row, which lower_new_rows() reads,
/// and what the model learned from the columns, such as the levels of the factors and the knots of the smooths.
class fitted_model {
 public:
  /// \brief The coefficients, one row each.
  ///
  /// Columns: `equation`, `term`, `label`, `estimate`, `standard_error`, `covariance`, `role` (`integrated`, `on_criterion`
  /// or `held`), `state` (`estimated`, `held`, `at_kink`, `boundary`, `to_plus_infinity` or `to_minus_infinity` (the
  /// likelihood goes on growing as the coefficient goes there: the estimate is where the search stopped, and has no standard
  /// error), or for the place of a break-point also `not_located`, and `between_values` for that of a jump) and
  /// `held_because`, a sentence for a held coefficient. The coefficients of a block have an empty `equation`.
  ///
  /// The standard errors are the square roots of the diagonal of covariance() with
  /// `covariance_kind::with_criterion_uncertainty`: they count that the numbers on the criterion were estimated. They are NaN
  /// when the second derivative of the criterion has no inverse. In a model with break-points those of the effects of the
  /// subjects take the estimates as known. The column `covariance` names the kind, `with_criterion_uncertainty` or `conditional`.
  const result_table& coefficient_table() const;
  /// \brief The same table with the standard errors of a kind.
  /// \param kind What is taken as known. With `conditional` a coefficient on the criterion keeps the standard error of its
  ///   estimate, since it is not known given itself.
  /// \throw laplace::model::model_error For `with_criterion_uncertainty` in a model with break-points of each subject (code
  ///   `not_applicable`).
  result_table coefficient_table(covariance_kind kind) const;
  /// \brief The effects of the levels of the groupings, one row for each level and column.
  ///
  /// Columns: `grouping`, the factor; `level`; `equation` and `term`, as in coefficient_table(); `column`, what the effect
  /// multiplies: `1` for the constant, the name of an explanatory variable, or that of a coordinate of a block, as in the names
  /// of the hyperparameters; `estimate`, `standard_error`, `covariance` and `state`, as in coefficient_table(). Levels without
  /// rows are included. The table has no rows for a model without groupings.
  /// \param kind What the standard errors take as known; empty: as coefficient_table() without a kind.
  /// \throw laplace::model::model_error As coefficient_table() with a kind.
  result_table effect_table(std::optional<covariance_kind> kind = {}) const;
  /// \brief The hyperparameters, one row for each block of coefficients that reads one.
  ///
  /// Columns: `equation`, `term`, `part`, `name`, `of_term`, `label`, `estimate`, `standard_error`, `free_estimate`,
  /// `free_standard_error`, `state` (`estimated`, `held`, `chosen` among candidates, `boundary` or `infinite`) and
  /// `shared_name`. A hyperparameter with an equation has a row for each coefficient, on the free scale: `of_term` is its term
  /// in the equation and `label` its name; both are empty in the other rows. `infinite` is a coefficient that goes to
  /// infinity, because the hyperparameter reaches the end of its domain at some levels. The standard errors do not count
  /// that a value was chosen.
  const result_table& hyper_table() const;
  /// \brief The hyperparameters with an equation, evaluated at each level of the data of the fit, with Wald intervals.
  ///
  /// Columns: `equation`, `term`, `part`, `name` (the hyperparameter, or `correlation(<first>, <second>)` for a block with
  /// three or more correlated coordinates), `quantity` (`hyperparameter` or `correlation`), `level`, `same_as` (the label of
  /// the first level with the same weights in all the equations of the block, or its own label), `estimate`, `standard_error`,
  /// `lower`, `upper` and `state` (`estimated`, `held`, `boundary` or, for a correlation, `given_boundary` as in
  /// correlation_table()). A fit without equations gives a table without rows.
  /// \param level The confidence level, in (0, 1).
  /// \throw laplace::model::model_error With code `invalid_number` for a level outside (0, 1).
  result_table hyper_value_table(double level = 0.95) const;
  /// \brief The hyperparameters with an equation, evaluated at each row of new data, with Wald intervals.
  ///
  /// Columns: as hyper_value_table(double), with `row` (counted from one) in place of `level` and `same_as`. A row with a
  /// missing value in a column read by an equation of the block has NaN and the state `missing`. A fit without equations gives
  /// a table without rows.
  /// \param data The new data.
  /// \param level The confidence level, in (0, 1).
  /// \throw laplace::model::model_error With code `invalid_number` for a level outside (0, 1), or what lower_new_rows() refuses
  ///   for the columns of the equations.
  result_table hyper_value_table(const data_table& data, double level = 0.95) const;
  /// \brief The parameters of the law that are one number, on their natural scale.
  ///
  /// Columns: `parameter`, `estimate`, `standard_error` and `covariance`, as in coefficient_table(), and `state`
  /// (`estimated`, `held` or `boundary`). A parameter with
  /// an equation for each component has a row for each, such as `mu[2]`. The weights of the components, the moves between
  /// hidden states and the law of the first state are probabilities, the last weight and staying included, and so are the
  /// probabilities of several points of mass, when the equation of each is a constant alone.
  const result_table& constant_parameter_table() const;
  /// \brief The same table with the standard errors of a kind.
  /// \param kind What is taken as known. With `conditional` a probability that reads integrated coefficients and
  ///   coefficients on the criterion has none.
  /// \throw laplace::model::model_error As coefficient_table() with a kind.
  result_table constant_parameter_table(covariance_kind kind) const;
  /// \brief The correlations that the model estimates as constants, one row for each pair of names.
  ///
  /// Columns: `equation`, `term` and `part`, as in hyper_table(), of the coefficients that have the correlation, all three empty for
  /// the response; `first` and `second`, the names of the two, the columns of the response or the coordinates of the law of the
  /// coefficients; `estimate`; `standard_error`, by the delta method; `state` (`estimated`, `held`, `given_boundary` or `boundary`).
  ///
  /// The pairs follow the rows of the lower triangle of the matrix. The states are `estimated`; `held`, when every number
  /// that the correlation reads is held; `given_boundary`, when a number that it reads is at the end of its domain and
  /// others are estimated: the standard error takes that number as known, as those of the coefficients do; and `boundary`,
  /// when the correlation itself goes to -1 or 1 there, or reads only numbers at their end: no standard error.
  /// A matrix without correlations has no rows, nor has a law across the levels of a grouping, or the correlation
  /// of a response when one of its numbers has an equation that is not a constant (predicted_correlations() gives that one for
  /// each row), nor has a law of effects with an equation for a hyperparameter: hyper_value_table() gives its values. For a
  /// Student t law they are the correlations of its scale matrix, and for a copula those of the scores.
  result_table correlation_table() const;
  /// \brief The correlations, and optionally the standard deviations of the coefficients, with Wald intervals.
  ///
  /// Columns: `quantity` (`correlation` or `standard_deviation`), `equation`, `term`, `part`, `first`, `second` (empty for
  /// a standard deviation), `estimate`, `standard_error`, `lower`, `upper`, `state`, `covariance` (the kind, `conditional`
  /// or `with_criterion_uncertainty`), `note`. The rows of a law are its standard deviations, when asked, and then its
  /// correlations. The states are `estimated`; `held`, when every number that the value reads is held; `given_boundary`,
  /// when a number that it reads is at the end of its domain and others are estimated, with `note` saying that the standard
  /// error takes that number as known; `boundary`, when a correlation itself goes to -1 or 1 there, or the value reads only
  /// numbers at their end, with no standard error; and `varies` below.
  ///
  /// With \f$r\f$, \f$s\f$ and \f$z\f$ the correlation, its standard error and the Gaussian quantile, the interval is
  /// \f$\tanh\{\operatorname{atanh} r \mp z s / (1 - r^2)\}\f$; for a standard deviation \f$d\f$ it is
  /// \f$d \exp(\mp z s / d)\f$. The ends are NaN where there is no standard error. Standard deviations are those of the
  /// coefficients, not of the response, and for a Student t law those of the law itself, not of its scale matrix: with `nu`
  /// of 2 or less they are infinite, and `note` says so. The correlation of a response of whose matrix a number has an
  /// equation has a row with NaN, the state `varies` and the reason in `note`: predicted_correlations() gives it for each row.
  /// \param request The interval options and whether to include standard deviations.
  /// \throw laplace::model::model_error With code `invalid_number` for a level outside (0, 1), and `not_applicable` for
  ///   another statistic or reference.
  result_table correlation_table(const correlation_request& request) const;
  /// \brief The law of the response at the estimates, one row for each row of the data that the fit used, in their order.
  ///
  /// Columns: `row`, the row of the data counted from one; one column for each parameter of the law, by its name; and
  /// `log_density`, the logarithm of the density or of the probability of the response, not multiplied by the weight of
  /// the row. The parameters are those that the law reads: on their natural scale, except the entries of a matrix and
  /// the shares, which are on their free scale. In a recursion they are the filtered ones, given the past. With components
  /// there is a column for each parameter of each component, such as `mu[2]`, and none for the weights or the moves.
  /// With a Box-Cox or Yeo-Johnson response the column `exponent` before `log_density` has the exponent of each row.
  /// At a row without a response, `log_density` is NaN. The coefficients of a recursion that have an equation follow,
  /// on their natural scale and with the names of their equations, such as `mu.xi[1]`: with them the coefficients of
  /// the past states that share their scale.
  const result_table& row_table() const;
  /// \brief The break-points of each subject of a model with a break-point term: means and standard deviations given the
  /// response, at the estimates.
  ///
  /// Columns: `equation`, `term`; `break_point`, its number from one; `subject`; `position`, `change` and `jump`, whole
  /// values, the shared part included, each followed by its `position_standard_deviation`, `change_standard_deviation`,
  /// `jump_standard_deviation`, which take the estimates as known; `effective_share`, the share of the points of the subject
  /// that carries its value. `jump` is NaN but for the kind `slope_and_jump`. No rows without a break-point term, or
  /// with places common to all the rows.
  const result_table& subject_break_points() const;
  /// \brief The places of the break-points, one row for each: the average over the subjects with rows in the fit when each has
  /// its own, the place itself when it is common to all the rows.
  ///
  /// Columns: `equation`, `term`, `break_point`, `position`, `standard_error`, `lower`, `upper`, `lower_state`,
  /// `upper_state`, `between_lower`, `between_upper` and `note`. The place of a jump common to all the rows lies between two
  /// values of its column, `between_lower` and `between_upper`, where every place is the same fit; it has no standard error. The
  /// two are NaN for every other place. Places common to all the rows have no interval in this version. The states are `found`, `open` (the likelihood never falls far enough on that side, and the
  /// end is infinite), `searches_ran_out`, `failed` and `not_computed`. The interval is that of fit_options::break_points.
  /// No rows without a break-point term.
  const result_table& break_point_table() const;
  /// \brief The candidate values, one row for each combination, without rows when there are none.
  ///
  /// The strongest penalty comes first; with several hyperparameters a strength varies fastest. Columns: one for each
  /// hyperparameter with candidates, called by its shared name or by its equation, term and name separated by commas;
  /// `chosen`, 1 in one row; `state`, that of the certificate of the fit to all the rows; `log_likelihood`, the
  /// conditional one; `nonzero`, how many of the coefficients that read a candidate are not zero; `marginal_criterion`, its
  /// value, or NaN when the fit has none; `kink_integral` and `kink_correction`, what the criterion used for a penalty with kinks;
  /// `rule_value`, what the rule minimizes, NaN in a row that it cannot use; `rule_standard_error`, in a cross-validation;
  /// `reason`, why the rule cannot use the row, empty where it can.
  const result_table& selection_table() const;
  /// \brief The coefficients that read a candidate value, at each candidate.
  ///
  /// Columns: `candidate`, the row of selection_table() counted from one, `equation`, `term`, `label` and `estimate`.
  const result_table& selection_coefficient_table() const;
  /// How the value was chosen; not set without candidates.
  const std::optional<selection_summary>& selection() const;
  /// \brief The probability of each component given the responses, for a mixture or for latent classes.
  ///
  /// Columns, for a mixture: `row`, as in row_table(), and `component_probability[1]`, `component_probability[2]` and so
  /// on, one for each component, given the response of the row. For latent classes there is a row for each level:
  /// `grouping`, `level`, and the same columns, given all the responses of the level. The estimates are taken as known. NaN
  /// for a level without rows, and where the responses have probability 0 in every component.
  /// \throw laplace::model::model_error If the law of the response has no components, or has hidden states (code
  ///   `not_applicable`).
  result_table component_probability_table() const;
  /// \brief The probability of each hidden state at each row that the fit used, in the order of the data.
  ///
  /// Columns: `row`, as in row_table(), and `state_probability[1]`, `state_probability[2]` and so on, one for each state. The
  /// estimates are taken as known. NaN where the responses taken as known have probability 0 in every state.
  /// \param given The responses of the series that are taken as known.
  /// \throw laplace::model::model_error If the law of the response has no hidden states (code `not_applicable`).
  result_table state_probability_table(state_information given = state_information::whole_series) const;
  /// \brief The probabilities of the moves between the hidden states, a row for each row of `data`.
  ///
  /// Columns, with K states: `transition[a, b]` for each a and then each b from 1 to K, the probability of state b in the
  /// next row of the series for state a in this one, staying (b equal to a) included, so that the K columns of one a sum to
  /// one; then `standard_error(transition[a, b])` in the same order. A move with an equation reads the explanatory variables
  /// of this row, and its standard error is by the delta method. A constant move has the same numbers in every row, those of
  /// constant_parameter_table().
  /// \param data The columns that the equations of the moves read; a constant move reads none.
  /// \param kind What the standard errors take as known; when it is empty, the kind of coefficient_table().
  /// \throw laplace::model::model_error If the law of the response has no hidden states, or if the equation of a move has an
  ///   offset, an effect of a grouping, a formula or a curve, also inside a named value that it reads (code `not_applicable`);
  ///   what term_sum_table() throws for the columns.
  result_table transition_probability_table(const data_table& data, std::optional<covariance_kind> kind = {}) const;
  /// What the fit reached.
  const fit_certificate& certificate() const;
  /// The marginal log-likelihood when the fit has a marginal criterion or break-points, the conditional one otherwise.
  fitted_likelihood log_likelihood() const;
  /// The log-likelihood of the response given every coefficient at its estimate.
  double conditional_log_likelihood() const;
  /// What the fit minimized.
  const fitted_criterion& criterion() const;
  /// The model.
  const model_description& description() const;
  /// The plan that the fit followed.
  const model_plan& plan() const;
  /// \brief What the library chose in the model and that the description does not say, such as the interval of a smooth or a
  /// coefficient held at zero.
  const std::vector<lowering_decision>& lowering_decisions() const;
  /// \brief The covariance of the coefficients, as coefficient_table() shows them.
  ///
  /// `names` has the columns `equation`, `term` and `label`. With `covariance_kind::conditional` it is that of
  /// the integrated coefficients, and the numbers on the criterion are taken as known. With
  /// `covariance_kind::with_criterion_uncertainty` it is one matrix of the integrated coefficients and of those on the
  /// criterion: with \f$P\f$ the conditional one, zero for a coefficient on the criterion, \f$W\f$ criterion_covariance() and
  /// \f$J\f$ the derivative of the coefficients in the numbers on the criterion, it is \f$P + J W J^\top\f$. The two are
  /// equal when nothing is on the criterion. A coefficient without a standard error in coefficient_table() has NaN.
  /// With `hyper_equations` the coefficients of the equations of the hyperparameters come after the others, as numbers on the
  /// criterion, and `names` has two more columns: `name`, the hyperparameter, and `of_term`, the term in its equation, both
  /// empty in the other rows. Such a coefficient without a standard error in hyper_table() has NaN; a held one has no row.
  /// \param kind What is taken as known.
  /// \param terms The terms, as coefficient_table() names them, in any equation; empty: all.
  /// \param hyper_equations Whether the matrix has the coefficients of the equations of the hyperparameters, those of the
  ///   blocks of `terms` when it is not empty.
  /// \throw laplace::model::model_error For `hyper_equations` with `conditional`, if the fit has not converged, if the coefficients asked for are all held or, with
  ///   `conditional`, on the criterion, if a sum of coefficients is at a kink, or if `with_criterion_uncertainty` lacks the
  ///   mode derivative or criterion_covariance() (code `not_applicable`); for an unknown term (`unknown_name`); for a matrix that does not fit
  ///   in memory (`capacity_exceeded`).
  named_covariance covariance(covariance_kind kind = covariance_kind::with_criterion_uncertainty,
                              const std::vector<std::string>& terms = {}, bool hyper_equations = false) const;
  /// \brief Sums of coefficients, each multiplied by a weight, and the covariance matrix of the sums.
  ///
  /// `estimates` has the columns `estimate` and `covariance`, the kind used. The matrix is \f$A C A^\top\f$, with \f$A\f$ the
  /// weights and \f$C\f$ covariance() of the kind, and a held coefficient has variance zero. Coefficients that go to infinity
  /// can have a finite sum, as the constant and the effect of a level when the first level has only zeros: it has a variance.
  /// A sum that is not finite, or that reads another coefficient without a standard error in coefficient_table(), has a row
  /// and a column of NaN; so have all the sums when the fit has not converged, or lacks what the kind needs. With
  /// `conditional`, a sum that reads a coefficient on the criterion has the variance of the other kind, and the covariance of
  /// two such sums counts the numbers on the criterion too.
  ///
  /// A sum can also have coefficients of the equations of hyperparameters, named with `of_term` and `label`, beside the
  /// coefficients of the model. Those that go to infinity have a variance in a sum that they leave finite, as the constant and
  /// the difference of a group in the standard deviation of that group.
  /// \param combinations The sums. A coefficient given twice in one has the sum of its weights.
  /// \param kind What is taken as known; not set: `conditional` with break-points of each subject, otherwise
  ///   `with_criterion_uncertainty`.
  /// \throw laplace::model::model_error For an unknown name (code `unknown_name`), a weight that is not finite
  ///   (`invalid_number`), a matrix that does not fit in memory (`capacity_exceeded`), and `with_criterion_uncertainty` with
  ///   break-points of each subject or a coefficient of the equation of a hyperparameter with `conditional`
  ///   (`not_applicable`).
  combination_estimates linear_combinations(const std::vector<std::vector<weighted_coefficient>>& combinations,
                                            std::optional<covariance_kind> kind = {}) const;
  /// \brief The covariance of the numbers on the criterion: the hyperparameters on their free scale, then the coefficients.
  ///
  /// `names` has the columns `equation`, `term` and `name`. A hyperparameter that several blocks share has the names of the
  /// first. A coefficient is the one that coefficient_table() shows, as in covariance(): the constant of an equation with
  /// smooths is that of the curves with mean zero. An estimate at the end of its domain has NaN, and the others are computed
  /// without it; such a constant has NaN too when the fit lacks the mode derivative.
  /// \throw laplace::model::model_error If the fit has not converged, has nothing on the criterion, has a second derivative
  ///   of the criterion without an inverse, or has such a constant and a sum of coefficients at a kink (code `not_applicable`).
  named_covariance criterion_covariance() const;
  /// \brief The law of each row of the data of the fit, one row for each of them, in their order; NaN for a row that the
  ///   fit did not use.
  ///
  /// It has no standard errors, which need the explanatory variables, and a fit does not keep them: predict() on the data of
  /// the fit has them.
  /// \param quantities What to give; empty: predicted_parameters().
  /// \throw laplace::model::model_error If the law of the response does not have a quantity asked for (code `not_applicable`),
  ///   or for a probability outside \f$[0, 1]\f$ or a bound that is NaN (`invalid_number`).
  result_table fitted_value_table(const std::vector<predicted_quantity>& quantities = {}) const;
  /// \brief The residuals of the rows of the fit, one row for each row of its data, in their order.
  ///
  /// `quantile` gives `residual`, \f$\Phi^{-1}(u)\f$ with \f$u = (1 - v) F(y^-) + v F(y)\f$, and the two probabilities as
  /// `probability_below` and `probability_at_most`; \f$F\f$ is the distribution function of the row's law, within its window, and
  /// \f$v\f$ a uniform number. With latent classes \f$F\f$ is that of the mixture whose weights are the probabilities of the
  /// classes given the earlier rows of the level, in the order of the data. A row censored to \f$[l, r]\f$ has \f$F(l^-)\f$
  /// and \f$F(r)\f$. Under the model the residuals are
  /// standard Gaussian, apart from the estimation. The other kinds give `residual`, or `residual(<column>)` for each column of a
  /// vector response, from the mean and the variance within the row's window. They are not multiplied by the weights.
  ///
  /// For a Gaussian, Student t or power exponential vector and for a copula, `quantile` gives `residual(<column>)` for each
  /// component, from its marginal law; `joint`, one standard Gaussian number for the row, from the quadratic form of its
  /// observed components; and the text `no_joint_because`, which is not empty where `joint` is NaN. A row with an observed
  /// discrete component has no `joint`.
  ///
  /// A row that the fit did not use is NaN; a censored row is NaN in the other two kinds.
  /// \param kind What to compute.
  /// \param seed Of the uniform numbers, one for each row of the data, or for each component of a copula; read only by `quantile`, and only where the two
  ///   probabilities differ.
  /// \throw laplace::model::model_error If the law does not have what the residual reads, or for latent classes in a fit saved
  ///   by a version that did not keep these probabilities (code `not_applicable`).
  result_table residual_table(residual_kind kind = residual_kind::quantile, std::uint64_t seed = 1) const;
  /// \brief Draws of the response on the rows of a table.
  ///
  /// By default every draw has new effects of the levels of the groupings, drawn from their law at the estimates of its
  /// parameters. The law of an effect can be Gaussian (alone or joint with a covariance matrix), `gaussian1`, `gaussian2`,
  /// `gaussian3`, `student_t1`, `student_t2`, `logistic`, `cauchy`, `gumbel`, `skewnormal`, `pseudohuber` or `gamma1`
  /// transformed by `log`, different for each effect of a level and with a location that need not be zero. Each effect is
  /// drawn from a normal score \f$z\f$ as
  /// \f$b = F^{-1}(\Phi(z))\f$, where \f$F\f$ is its distribution function and \f$\Phi\f$ is the standard normal distribution
  /// function. The other coefficients, those of the smooths and of the penalized terms without a grouping included, stay at
  /// their estimates. With latent classes each level has one class in a draw.
  ///
  /// With a Box-Cox or Yeo-Johnson response the draws are on the scale of the response; one beyond the range of the
  /// transform is the end of the response there, 0 or an infinity.
  ///
  /// The response is that before censoring, within the window of the row where `data` has the columns of its limits. A draw
  /// does not depend on the number of draws, nor on the number of threads.
  ///
  /// In a model with a recursion or hidden states the rows of each series are drawn one after the other, each from the law
  /// given the responses drawn before it, and each series begins at its first row in `data` with the start of the model. A
  /// row whose response column is in `data` and missing there, in a model that goes on without it, has no draw and is missing
  /// in the result; the rows after a state that does not exist are missing. The order of the rows has the rules of a fit. The
  /// states of a chain are not in the result. A response that is censored or limited by row is refused with a recursion or
  /// hidden states.
  /// \param data The rows, those of the fit or others: the explanatory variables, the groupings and the data of the law. The
  ///   response is not read, except for missing values in a model with a recursion or hidden states that goes on without it.
  /// \param draws How many.
  /// \param seed Of the random numbers.
  /// \param request Which effects, and what to do with missing values.
  /// \return A column `draw[1]`, `draw[2]`, ... for each draw, or `draw[1](<column>)` for each column of a vector response, with a
  ///   row for each row of `data`.
  /// \throw laplace::model::model_error What predict() refuses, except new rows of a recursion or of hidden states; the order and gap rules of a fit in a series
  ///   (`repeated_position`, `missing_value`); new effects with a law that has kinks (such as `laplace1`),
  ///   with a joint Student t or power exponential law, or with explanatory variables in its law, or a response law without
  ///   draws (`not_applicable`); new effects with more levels than the fit has, or a censored or limited response with a
  ///   recursion or hidden states (`unsupported_combination`); no draws (`invalid_number`).
  result_table simulate(const data_table& data, int draws, std::uint64_t seed, const simulation_request& request = {}) const;
  /// \brief The law of each row of new data, one row for each of them, in their order.
  ///
  /// The new data need the explanatory variables, the groupings and the data of the law, not the response.
  ///
  /// With `standard_errors`, or a `covariance`, every column `q` has a column `q.standard_error` after all of them; then
  /// come `covariance`, the kind, and `no_error_because`, which says why one of the columns
  /// has none on the row. A quantity \f$q\f$ is a function of
  /// the coefficients \f$x\f$, and its standard error is \f$(g^\top C g)^{1/2}\f$, with \f$g = \partial q / \partial x\f$ and
  /// \f$C\f$ the covariance() of the kind: exact for a linear predictor, of first order for the others. An effect read at zero
  /// has no uncertainty, so the standard error is that of the centre of its law. What reads a
  /// coefficient on the criterion has the error of `with_criterion_uncertainty` under both kinds. There is none for what reads
  /// the break-points of a subject, nor in this version for the mean, the variance, a quantile and a probability of a bound.
  ///
  /// Averaged over the law of the effects, the mean and the probability of a bound are those of a response whose level is drawn
  /// from that law. The averages of a variance and of a quantile are not, and are refused.
  /// \param data The new data.
  /// \param request What to compute.
  /// \throw laplace::model::model_error What lower_new_rows() refuses: a column that is missing or of another kind, a
  ///   missing value, a new level, a model with a recursion or with hidden states; what fitted_value_table() refuses; the
  ///   variance or a quantile averaged over the law of the effects (`not_applicable`); or if the uncertainty of the
  ///   numbers on the criterion is asked for by name after a fit with break-points of each subject (`not_applicable`).
  result_table predict(const data_table& data, const prediction_request& request = {}) const;
  /// \brief What one term adds to the value of its equation, a row for each row of a grid, in their order.
  ///
  /// Columns: `estimate` and `standard_error`, on the scale of the equation, before the inverse of the link; `covariance`, the
  /// kind; and `no_error_because`, a text. A smooth
  /// without a factor and without a multiplier has mean zero over the rows of the fit when coefficient_table() shows a
  /// constant beside it, so that the curves and that constant add up. A curve that multiplies a number has mean zero over
  /// them, before the multiplication, when the coefficient of that number is shown beside it.
  /// The standard error is that of a sum of coefficients with covariance() of the same kind, and is NaN where a coefficient of
  /// the row has none.
  ///
  /// With `conditional` it is NaN on every row of a smooth, and `no_error_because` says why, when the criterion holds a
  /// coefficient that shares a part with the curve: the constant for which a function of the basis was left out, or a linear
  /// term in a variable of the smooth. With that coefficient taken as known, the error would depend on which function was
  /// left out. Another row that reads a coefficient on the criterion has the error of `with_criterion_uncertainty`.
  ///
  /// The curve of a break-point term is that of the
  /// subject that each row names when `grid` has the column of the subjects, without standard errors, as `no_error_because`
  /// says; otherwise it is that of the average subject, whose effects are zero, with the position of a jump taken as known by
  /// the standard errors. With places common to all the rows it is the latter always, with errors of the kind asked for; a fit
  /// with break-points of each subject has the kind `conditional` only.
  /// \param equation The equation, as coefficient_table() names it.
  /// \param term The term, as coefficient_table() names it: a linear term, a penalized one, a smooth
  ///   or a break-point term.
  /// \param grid The columns that the term reads, with those of the equations of its break-points; `argument` for a smooth of a value of the model. Other columns are not read.
  /// \param kind What the standard error takes as known; when it is empty, the kind of coefficient_table().
  /// \throw laplace::model::model_error For an unknown equation or term (code `unknown_name`); for a term of another kind
  ///   (`not_applicable`); for a column that is missing (`unknown_name`), of another kind, with a missing
  ///   value or infinite, or with a level that has no coefficients (`unknown_label`).
  result_table term_table(const std::string& equation, const std::string& term, const data_table& grid,
                          std::optional<covariance_kind> kind = {}) const;
  /// \brief The sum of what several terms of one equation add to its value, a row for each row of a grid.
  ///
  /// The estimate is the sum of those of the terms, as term_table() has them, and the standard error is that of the
  /// sum: it has the covariances between the terms. An example is \f$b z + d (z - \psi)_+\f$, a line with the change of its slope.
  /// In a sum of two terms or more the constant of the equation, `intercept`, can be one of them. With all the terms of an equation
  /// the sum is the linear predictor of predict(). The terms may read different columns, and each row of the grid has a value
  /// of each. With `conditional` a smooth and a coefficient on the criterion that shares a part with it have a standard error
  /// together. There is no standard error when one of the terms has none for another reason.
  /// \param equation The equation, as coefficient_table() names it.
  /// \param terms The terms, each once; the table of one term is term_table().
  /// \param grid The columns that the terms read.
  /// \param kind What the standard error takes as known; when it is empty, the kind of coefficient_table().
  /// \throw laplace::model::model_error What term_table() throws; without terms (code `missing_statement`), and for a term
  ///   named twice (`duplicate_name`).
  result_table term_sum_table(const std::string& equation, const std::vector<std::string>& terms, const data_table& grid,
                              std::optional<covariance_kind> kind = {}) const;
  /// \brief The effective degrees of freedom: a row for each term, and a last row `total`.
  ///
  /// Columns: `equation`, `term`, `coefficients`, those not held, and the places of break-points common to all the rows, one
  /// each; `degrees_of_freedom`, with the numbers on the criterion taken as known; and `corrected_degrees_of_freedom`, which
  /// also counts that they were estimated. NaN where the fit did not reach an estimate, or lacks the second derivative that a
  /// number needs.
  /// \throw laplace::model::model_error With break-points of each subject (code `not_applicable`).
  result_table degrees_of_freedom_table() const;
  /// \brief The test that each term is zero, with all the others in the model: a row for each term of each equation.
  ///
  /// Columns: `equation`, `term`; `kind`, such as `intercept`, `linear`, `smooth`, `tensor_smooth`, `random`, `penalized`,
  /// `block`, `smooth_of`, `recursion` or `break_point`; `statistic`; `reference`, its law without the term;
  /// `reference_degrees_of_freedom`; `p_value`; `method`; and `no_test_because`, the reason of a row without a test, whose numbers are NaN.
  /// The rows are not a sequence: no test depends on the order of the terms.
  ///
  /// The method `wald`, for coefficients without a penalty, has the covariance of coefficient_table() and a chi-squared law. The
  /// method `score`, for coefficients with a Gaussian law, is that of \ref model_fit "the page of the fit"; it makes no new fit.
  /// Terms whose effects have a law with an equation have no score test; after the rows of the coefficients come Wald tests for
  /// the non-constant terms of the equations of hyperparameters, with `equation` `<block>.<hyperparameter>` and `kind` `linear`.
  /// \throw laplace::model::model_error If the fit has not converged (code `not_applicable`).
  result_table term_test_table() const;
  /// \brief The effective degrees of freedom of the parts of a term: the columns of the effects of a grouping, and the levels of a
  /// smooth by a factor.
  ///
  /// Columns: `grouping`, `equation`, `term`, `column`, and `coefficients`, `degrees_of_freedom` and
  /// `corrected_degrees_of_freedom`, as in degrees_of_freedom_table(). There are two kinds of rows, and `grouping` tells them
  /// apart:
  /// - `grouping` is the factor: one row for each column of each term or block with a grouping, summed over the levels. The
  ///   four texts are those of effect_table();
  /// - `grouping` is empty: one row for each level of a smooth_term() or tensor_smooth_term() with a factor in `by`, summed over the
  ///   coefficients of the curve of that level, and `column` is the level. These rows come after the others.
  ///
  /// The rows of a term add up to its row in degrees_of_freedom_table(). One column alone can count more than its
  /// coefficients, or less than zero, when the columns are correlated. The other terms have no rows here, and a model without
  /// groupings and smooths by a factor gives a table without rows.
  /// \throw laplace::model::model_error With break-points of each subject (code `not_applicable`).
  result_table degrees_of_freedom_by_column() const;
  /// \brief The information criteria, one row each.
  ///
  /// Columns: `criterion`, `log_likelihood`, `degrees_of_freedom` and `value`. `conditional_aic` and `conditional_bic`
  /// read the likelihood given the coefficients and count `degrees_of_freedom` of degrees_of_freedom_table(), and
  /// `conditional_aic_corrected` its other total. `marginal_aic` and `marginal_bic`, present when the fit has a marginal
  /// criterion or break-points, read the marginal likelihood and count the numbers on the criterion and the integrated
  /// coefficients without a law: they compare only fits in which the latter are the same. With a break-point term only the
  /// two marginal rows are present, when its places are of each subject. Each place common to all the rows counts one, that of a
  /// jump too.
  /// \param observations The number whose logarithm the two BIC take for each degree of freedom, such as the number of
  ///   groups; empty: the number of rows used that have a response, or the sum of their weights.
  /// \throw laplace::model::model_error If `observations` is not a positive number (code `invalid_number`).
  result_table information_criterion_table(std::optional<double> observations = {}) const;

  /// \brief Made by fit().
  explicit fitted_model(std::shared_ptr<const fitted_model_data> data) : data_(std::move(data)) {}
  /// \brief What the functions of the library that take a fitted model read; its type is private to the library.
  const fitted_model_data& data() const { return *data_; }

 private:
  std::shared_ptr<const fitted_model_data> data_;
};

}  // namespace laplace::model
