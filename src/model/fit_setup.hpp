// The parts of fit(), private to src/model: what is prepared before the engine runs, what it leaves, and what is written
// from that.
#pragma once

#include "equation_ends.hpp"
#include "fitted_model_data.hpp"

#include <laplace/engine/break_point_fit.hpp>
#include <laplace/engine/common_break_points.hpp>
#include <laplace/engine/law_operations.hpp>
#include <laplace/model/data_table.hpp>
#include <laplace/model/description.hpp>
#include <laplace/model/fit.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace laplace::model::detail_fit {

using numbers = std::vector<double>;
inline constexpr double nan = std::numeric_limits<double>::quiet_NaN();

// The event of a fit whose criterion leaves out directions that nothing determines; its value is that of no likelihood.
inline constexpr const char* left_out_directions = "free_directions_left_out";

// What the search for the places common to all the rows found: one entry in `places` for each break-point, term after term.
struct common_place_search {
  struct place {
    std::string name;  // `mu.position[1]`
    double value = nan;
    int coordinate = -1;  // of its step; that of a jump is held at 0
    bool jump = false;
    bool at_limit = false, located = true;
    double lower = nan, upper = nan;  // of a jump: the values of the column that it lies between
  };
  common_break_point_search summary;
  std::string failure;  // the status of the fit that ended the search; empty: none did
  std::vector<place> places;
};
using common_place_trace = std::function<optimizers::optimizer_request(const engine::common_break_point_progress&)>;

// What the engine's search for the places reads, for a fit and for what follows it.
struct common_place_problem {
  engine::common_break_point_problem problem;
  engine::common_break_point_options<engine::law_table> options;
};

// The mean of the positive effects of a column x, estimated as one number, and the coefficient of the same column in the linear
// terms beside them. Where the law ends as one of location and scale, the data see only the sum of the two.
struct positive_mean {
  int mean = -1, scale = -1;  // in the numbers on the criterion; no scale: it is held, or has an equation, or the law has none
  int beside = -1;            // a coordinate
  double scale_step = -2.0;   // of the free scale when the logarithm of the mean moves by 1 towards that end
  std::vector<int> effects;   // the coordinates of the logarithms of the effects
};

struct fit_setup {
  lowered_model lowered;
  lowered_penalties penalties;
  compiled_form_request form_request;
  engine::row_model model;
  std::vector<std::optional<coordinate_role>> roles;  // by coordinate; none: held
  std::vector<int> on_criterion;                      // as in fitted_model_data
  std::vector<int> fixed;                             // the coordinates held
  std::vector<int> counted;                           // of those, the places of jumps that the determinant of the criterion counts
  std::vector<numbers> starts;                        // of the coordinates: one, or several for a recursion
  numbers hyper_start;                                // the free values of the estimated hyperparameters
  std::vector<int> user_hyper_start;                  // the hyperparameters whose start the user gave
  numbers second_hyper_start;                         // tried when the criterion has no value at the first one
  std::vector<centred_intercept> centred;
  std::vector<char> log_of_effect;                    // by coordinate: it is the logarithm of a positive effect
  std::vector<positive_mean> positive_means;
  std::vector<numbers> smooth_products;               // as in fitted_model_data
  double free_part_constant = 0.0;                    // as in fitted_criterion
  std::vector<certificate_event> events;
  std::vector<engine::design_entries> change_equations;  // common places: the design before write_change_columns()
  std::vector<char> user_places;                         // by break-point term: the user gives the start of its places
  std::optional<common_place_search> common_places;
  std::optional<kink_integral_kind> kink_integral;    // the integral of the first candidate of a path, which the others take too
};

// From a model that check() accepts to the arguments of the engine. `trace` is called at the steps of the fits that compare starts
// of the coefficients inside a curve; empty: nothing is called. A stop request ends them, with the best start so far.
fit_setup prepare_fit(const model_description& model, const data_table& data, const model_plan& plan,
                      const fit_options& options, const optimizers::optimizer_trace& trace = {});

// The diagonal of the information of the log-likelihood at x; `expected`: the expected one, which not every law has.
numbers information_diagonal(const engine::row_model& m, bool expected, const numbers& x);

// For a model with random break-points: replaces the coefficients in `u`, a start of its search (the free hyperparameters, then the
// coefficients that the levels share), by those of a fit at these hyperparameters in which every position is held at its value in
// `u`. The coefficients held, those of the positions and those whose start is among `given` do not change. Returns false, with `u`
// as it was, where the gain is 3 or less for each subject, where a direction is determined by nothing, or where that fit does not
// converge or sends a coefficient towards infinity. The gain is how much the fit raises the log-likelihood of the rows less the
// penalty of the effects (minus the logarithm of their density). `expected`: as in information_diagonal(). `trace` may be empty;
// a stop request ends the fit and gives false.
bool start_at_held_places(const fit_setup& s, const std::vector<start_value>& given, bool expected,
                          const optimizers::optimizer_trace& trace, numbers& u);

// From a model that check() accepts and `values`, by the names of the tables of a fit, to what simulate() reads: the lowering,
// the penalties, the coordinates in `starts` and the free hyperparameters in `hyper_start`. `model` is not built. Refuses a
// model with a number that has no value. With `drawn_effects` those of the levels need none, and their law needs all of its.
fit_setup prepare_simulation(const model_description& model, const data_table& data, const model_plan& plan,
                             const std::vector<start_value>& values, bool drawn_effects);

// fit_setup::centred, and the same for the curves of values of the model, whose argument is taken at the coordinates x.
std::vector<centred_intercept> centred_at(const fit_setup& s, const numbers& x);

// The derivatives of the log-likelihood in the coordinates.
numbers log_likelihood_gradient(const engine::row_model& m, const numbers& x);

// The role of every coordinate; none: held.
std::vector<std::optional<coordinate_role>> coordinate_roles(const model_description& model, const lowered_model& lowered,
                                                             const lowered_penalties& penalties, bool likelihood);

// Starts of a law with components, from the response alone: `options.restarts` of them, one without it. The first one gives
// every component an equal share of the rows, by the size of the response or, when no component has a location of its own,
// by its distance from the median, and `form`, the compiled form of the law, gives the start of a component from its share.
// A constant that several parameters read takes the mean of their starts; where a parameter adds two, least squares.
// Throws a model_error with `missing_statement` when the first start does not exist; a later one that does not is left out.
std::vector<numbers> component_start_values(const data_table& data, const lowered_model& low,
                                            const distrib_compiled_form& form, const fit_options& options);

// The coordinates of the same model after the component order[k - 1] has become the component k (counted from one). None where
// the components have different coefficients, or one held or with a law: their numbers then mean something.
std::optional<numbers> reorder_components(const lowered_model& low, const lowered_penalties& penalties, const numbers& x,
                                          const std::vector<int>& order);

// The order of the components by increasing mean over the rows of the first location parameter of the law; `parameters` are
// the natural parameters of the rows, row by row, `n_params` for each.
std::vector<int> components_by_location(const lowered_model& low, const numbers& parameters, std::size_t n_params);

// The probabilities whose log-ratios against the last one are given, the last one included, and their standard errors from the
// covariance of the log-ratios, by columns: with p the probabilities, Var(p_a) = sum_bc p_a (d_ab - p_b) p_a (d_ac - p_c) C_bc.
struct probability_estimates {
  numbers value, error;
};
probability_estimates probabilities_of_ratios(const numbers& ratios, const numbers& covariance);

// A component of the law that has closed at the end of a search.
struct closed_component {
  enum class how { empty, move_at_zero, one_value };
  how closed = how::empty;
  int component = 0;             // counted from one; for a move, the state left
  int to = 0;                    // for a move, the state reached
  double value = 0.0;            // the expected units, the probability of the move, or the spread
  bool unbounded = false;        // the likelihood grows without end there
  std::vector<int> coordinates;  // those that no longer mean anything
};

// The components without expected units, the constant moves that are not expected to happen once, and the components that
// have closed on one value of the response, or on rows that they fit exactly. None for a law without components.
std::vector<closed_component> closed_components(const fit_setup& s, const numbers& x);

// A coordinate that goes to infinity; `direction` is 1 or -1.
struct infinite_estimate {
  int coordinate = 0;
  int direction = 0;
};

// Where a search over the criterion ended without converging, or not at a minimum, and the curvature H of the coefficients is almost singular:
// the lowest eigenvalue of S^-1 H, S the second derivative of the penalties, and the part x_j (S x)_j of each coordinate
// in its eigenvector x.
struct vanishing_mode {
  double eigenvalue = nan;
  numbers part;
  bool expected_information = false;  // the criterion can have the expected information in its determinant
};

// What the engine leaves at the end of a fit.
struct fit_outcome {
  std::optional<optimizers::optimizer_report> criterion_search;
  search_summary coefficient_search;
  bool coefficient_search_ended_well = true;
  bool stopped = false;  // the progress function asked for it
  numbers x, u;
  double value = nan;        // of what was minimized
  double conditional = nan;  // the log-likelihood at x
  engine::marginal_criterion_counts counts;
  engine::curvature_pivots coefficient_pivots;
  std::optional<engine::curvature_pivots> determinant_pivots;
  bool curvature_has_factor_by_design = true;  // false: a penalty whose kink admits no second derivative there
  numbers criterion_hessian, criterion_gradient;
  std::vector<boundary_coordinate> boundary;  // `value` is not filled in
  std::vector<int> boundary_index;            // in u
  std::vector<positive_mean> no_finite_mean;  // of effects that the data do not tell from Gaussian ones
  std::vector<equation_end> equation_ends;    // those of `boundary_index` that are directions of the coefficients of an equation
  std::vector<int> without_effect;            // in u: the correlations held at 0 because a scale went to 0
  numbers variance;                           // the diagonal of the inverse curvature; NaN where it says nothing
  std::vector<int> undetermined;              // coordinates that data and penalties leave free
  int left_out = 0;                           // free directions that the criterion does not integrate over: free_at_every_point()
  std::vector<closed_component> closed;       // of a law with components
  std::vector<infinite_estimate> infinite;    // coordinates of the lowered model, in increasing order
  std::vector<centred_intercept> centred;     // of the setup, and those beside a smooth of a value at x
  numbers centred_variance;                   // of each centred constant, the hyperparameters fixed
  std::vector<numbers> centred_slope;         // its derivative in u
  std::map<int, numbers> ratio_columns;       // columns of the inverse curvature for integrated ratio coordinates
  std::vector<std::vector<int>> kinks;        // for each kink that holds the point, the coordinates it reads
  std::vector<char> at_kink;                  // by coordinate
  engine::symmetric_entries information, penalty_curvature;
  numbers mode_derivative;
  int starts_tried = 1;
  std::vector<int> flat_start;                // of those, the ones whose start is where the criterion does not change
  std::optional<double> moved_search_tolerance{};  // of the search that went on from a point before the plateau where one had stalled
  int lower_modes = 0;  // by points: groups whose points stand around a mode that is not their highest, at the end
  bool second_start = false;  // the criterion had no value at the first start, and the search began from another
  std::optional<vanishing_mode> vanishing;  // of a search that did not converge, or that ended where the criterion has no minimum
  double inner_tolerance = 1e-6, outer_tolerance = 1e-6;
  std::optional<search_summary> first_coefficient_search{};  // of a chosen optimizer, before those of Newton
  std::optional<quadrature_check> integral{};  // of the effects by points
};

// The inverse of the second derivative of the criterion without the coordinates at a boundary, by columns, with zeros
// there; empty when it has no factor.
struct criterion_covariance {
  curvature_summary curvature;
  numbers entries;
};
criterion_covariance invert_criterion_hessian(const fit_outcome& o);

// The scale of a joined effect that has gone to 0 at u, at every level when it has an equation.
struct vanished_scale {
  std::size_t coordinate = 0;    // in u; with an equation, that of its first coefficient
  std::vector<int> coordinates;  // that one, or those of all its coefficients
  int block = 0, law = 0;        // its block, and its number in it
  double value = nan;            // on the natural scale; with an equation, that of the level nearest to its start
  std::vector<int> correlations; // in u: those of this effect alone, when the structure has them
};
std::vector<vanished_scale> vanished_scales(const fit_setup& s, const numbers& u);

fit_certificate make_certificate(const fit_setup& s, fit_outcome& o, const criterion_covariance& w);
void describe_boundary(const fit_setup& s, fit_outcome& o);

void write_tables(const fit_setup& s, const fit_outcome& o, const criterion_covariance& w, fitted_model_data& d);

// Moves into the result the numbers of a search that information_criteria() and the other functions after a fit read; `rows`
// is the number of rows used.
void keep_estimates(fitted_model_data& d, const fit_setup& s, fit_outcome& o, const criterion_covariance& w, std::size_t rows);

// fitted_model::information_criterion_table(), and what the choice among candidate values reads. Beside the numbers of
// keep_estimates() it needs the certificate, the kind and the value of the criterion and the log-likelihood.
result_table information_criteria(const fitted_model_data& d, std::optional<double> observations);

// The places of break-points common to all the rows that the degrees of freedom count beside the coefficients.
double places_without_coefficient(const fitted_model_data& d);

// Moves into the result what the functions after a fit read. Call it once, after write_tables().
void keep_for_later(fitted_model_data& d, fit_setup& s, fit_outcome& o, const criterion_covariance& w,
                    std::int64_t data_rows);
std::int64_t mark_of(std::initializer_list<const numbers*> values);  // equal for equal numbers

// Break-points at places common to all the rows. Moves the starts of their places out of `starts` and writes their columns
// at the start; without starts the places are spread over the values of the column.
void start_places(fit_setup& s, std::vector<start_value>& starts);
// The coordinate of the place of a slope is on the criterion when the coefficients of its change are; that of a jump is held.
void set_roles_of_places(const lowered_model& low, std::vector<std::optional<coordinate_role>>& roles);
// The coordinates of the places of jumps with coefficients that the marginal criterion integrates.
std::vector<int> counted_places(const lowered_model& low, const std::vector<std::optional<coordinate_role>>& roles);
// The problem and the options of the search. It moves `change_equations` out of `s`, whose design must have the columns of
// start_places().
common_place_problem common_place_problem_of(fit_setup& s, const model_plan& plan, const fit_options& options,
                                             common_place_trace trace);
// Finds the places, writes their columns and leaves the model, the start and the roles for the last fit.
void place_common_break_points(fit_setup& s, const model_plan& plan, const fit_options& options, common_place_trace trace);
void certify_common_places(const fit_setup& s, const fit_outcome& o, const criterion_covariance& w, fit_certificate& c);
void write_common_break_points(const fit_setup& s, fitted_model_data& d);  // after write_tables()

// The route of a model with break-points: from the plan in d to all the rest of it, the elapsed time apart.
void fit_with_break_points(fitted_model_data& d, const data_table& data, const fit_options& options,
                           const fit_progress_callback& callback);

// The break-point whose average position is the coordinate j alone: its term and its number, or -1 and 0. With explanatory
// variables in the equation of the position no coordinate is.
std::pair<int, int> average_position_of(const lowered_model& low, std::size_t j);

// Intervals of entries of the outer vector of a fit with break-points of each subject, by the likelihood ratio, the score or the
// gradient of the marginal likelihood, whose maximum is searched again from the estimates.
std::vector<engine::break_point_interval> break_point_intervals(const fitted_model& fit, const data_table& data,
                                                                const std::vector<std::size_t>& entries,
                                                                const engine::interval_request& request,
                                                                const fit_progress_callback& callback);

std::string status_text(optimizers::optimizer_status status);

// "equation, term, label" of a coordinate, and the owner of a hyperparameter
std::string coordinate_text(const lowered_coordinate& c);
std::string owner_text(const std::string& equation, const std::string& term);
// `sigma`, or `group[a], lambda` for a part of a term
std::string hyperparameter_label(const penalized_block& b, std::size_t k);
// `sd: treated`: a coefficient of the equation of a hyperparameter
std::string equation_label(const penalized_block& b, std::size_t k, const equation_column& c);
// the hyperparameter `a` of the criterion, or the coefficient of an equation, by the first equation that reads it
std::string outer_label(const lowered_penalties& p, std::size_t a);

// The length of one unit of each number on the criterion that is a hyperparameter: for a coefficient of an equation 1 / max|w|,
// so that no level moves by more than one unit of the free scale.
numbers units_of_hyperparameters(const lowered_penalties& p);

// Rethrows an exception of the engine as a model_error in the terms of the user.
[[noreturn]] void throw_engine_refusal(const std::string& text, const lowered_model* lowered,
                                       const std::vector<std::int64_t>& rows);

// The optimizers of the options. The tolerance of a search is that of its optimizer, or the option, or `otherwise`.
//
// Of the criterion: the tolerance and the iterations that the settings have are in `limits`, where the checks after the search
// read them. Only the tolerance of an optimizer that stops by a length stays in its settings.
optimizers::chosen_optimizer outer_optimizer_of(const fit_options& options, double otherwise);
// Of the inner fit; empty: Newton with its default settings. The tolerance is that of the optimizer itself: one that runs
// before Newton hands over to it there, and Newton ends at inner_tolerance_of().
std::optional<engine::inner_optimizer_options> inner_optimizer_of(const fit_options& options, double otherwise);
double inner_tolerance_of(const fit_options& options, double otherwise);
// The iterations, the optimizer and the curvature of the inner fits of a criterion, for fit() alone: what evaluates it again
// starts at the estimates, with Newton.
void set_inner_search(engine::laplace_marginal_criterion<engine::law_table>& c, const planned_options& planned,
                      const fit_options& options, double inner_tolerance);

// Shared by fit() and what evaluates its criterion again.
engine::row_curvature engine_curvature(curvature_kind k);
void set_criterion_options(engine::laplace_marginal_criterion<engine::law_table>& c, const planned_options& options);
double conditional_log_likelihood(const engine::row_model& model, const numbers& x);

}  // namespace laplace::model::detail_fit
