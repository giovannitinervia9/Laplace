// The plan of a fit: what the library decides for a described model before any number is computed. Plain host data on the
// standard library alone; laplace/engine/law_capabilities.hpp holds no Kokkos type.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <laplace/engine/law_capabilities.hpp>
#include <laplace/model/data_table.hpp>
#include <laplace/model/description.hpp>
#include <laplace/model/validate.hpp>

namespace laplace::model {

/// \ingroup model_plans
/// \brief What a fit maximizes.
enum class fit_route {
  penalized_likelihood,  ///< the penalized log-likelihood, over every coefficient that is not held
  marginal_criterion,    ///< the Laplace marginal criterion, over the hyperparameters and some of the coefficients
  /// The likelihood of a model with break-points, over the hyperparameters and every coefficient shared by the subjects.
  /// The effects of the subjects are integrated by points or by merged histories.
  break_points
};

/// \ingroup model_plans
/// \brief The compiled form of the law of the response.
///
/// `needed` and `windowed` are the members of the compiled_form_request with which find_compiled_form() was called, so the
/// same call with the law of the description gives the same form in the same program.
struct planned_law {
  std::string law;                             ///< the name of the law
  std::string form;                            ///< the name of the compiled form, as form_text() gives it
  std::string cost;                            ///< what the choice of the form costs; empty: nothing
  engine::law_capabilities needed;             ///< what the model needs of the kernels
  bool windowed = false;                       ///< the response is censored or has a window per row
  std::vector<std::string> held_by_offset;     ///< the held parameters, each fed by a linear predictor of its own
  bool expected_information = false;           ///< the form has an expected information; false for a transformed response
  bool operator==(const planned_law&) const = default;
};

/// \ingroup model_plans
/// \brief The link of a parameter of the law.
struct planned_link {
  std::string parameter;    ///< the parameter, with the component in brackets when each has its own equation
  map_description link;     ///< the link
  bool by_default = false;  ///< no equation wrote it
  bool constant = false;    ///< the parameter has no equation, and is one number
  bool operator==(const planned_link&) const = default;
};

/// \ingroup model_plans
/// \brief The role of the coefficients of a term, or of some of them.
///
/// A term whose coefficients have different roles has an entry for each: first those that name their coefficients, last the
/// one for all the others, whose list `coefficients` is empty. Of a smooth whose free part is on the criterion, the entry before the
/// last has the labels `free[1]`, `free[2]`, ..., which each of its curves has.
struct planned_term {
  /// The equation: a parameter, a named value, or the place of an equation inside a term, such as `mu.Asym`. Empty for a
  /// block of coefficients and for penalized terms with a joint law.
  std::string equation;
  std::string term{};                     ///< the identifier of the term, or the name of the block
  std::vector<std::string> coefficients;  ///< the labels, as the user wrote them; empty: all those not named elsewhere
  std::optional<coordinate_role> role;    ///< the role; not set: held
  std::string reason;                     ///< why
  bool free_on_criterion = false;         ///< of a smooth: what its penalty leaves free is on the criterion, and this entry has the rest
  bool operator==(const planned_term&) const = default;
};

/// \ingroup model_plans
/// \brief A hyperparameter of the law of a group of coefficients.
struct planned_hyperparameter {
  std::string equation{};                     ///< the equation of the term; empty for a block and for joined terms
  std::string term{};                         ///< the identifier of the term, or the name of the block
  std::string part{};                         ///< the level of a curve by levels of a factor; empty: the whole term
  std::string name{};                         ///< the name that its law gives it
  hyper_state state = hyper_state::estimate;  ///< what the fit does with it
  std::string shared_name{};                  ///< those with the same name are one hyperparameter; empty: not shared
  /// The terms of its equation, whose coefficients are among model_plan::terms with the equation "block.name", such as
  /// `u.sd[1]`, or with the name of the value that has them. Empty: it has no equation.
  std::vector<std::string> terms{};
  std::int64_t candidates = 0;  ///< how many candidate values it has; 0: it has none
  bool operator==(const planned_hyperparameter&) const = default;
};

/// \ingroup model_plans
/// \brief How much of something the model uses.
struct planned_count {
  std::string what;                   ///< what is counted
  std::int64_t count = 0;             ///< how much the model uses
  std::optional<std::int64_t> limit;  ///< what the engine holds for this model; not set: no limit
  std::string detail{};               ///< what uses it; may be empty
  bool operator==(const planned_count&) const = default;
};

/// \ingroup model_plans
/// \brief The step of the engine that a recursion or a chain uses.
enum class recursion_step_choice {
  none,          ///< the model has no recursion and no chain
  one_lag,       ///< `gas`: one lag of the score and one of the state, one or both with an equation
  several_lags,  ///< `gas_pq`: lags 1 to 4 of the score and of the state
  joint_levels,  ///< `gas_joint`: several levels, scores of other parameters, terms inside the step
  two_states,    ///< `regime2`: a chain of 2 states whose transitions have equations
  several_states ///< `regime`: a chain of 2 to 4 states with constant transitions
};

/// \ingroup model_plans
/// \brief Where the starting value of a parameter comes from.
enum class start_origin {
  user,       ///< fit_options::starts, or the start written beside the parameter of a formula
  law,        ///< the starting values that the law computes from the response
  margins,    ///< a copula: each margin by itself, the correlations at 0, the degrees of freedom at 5
  curve,      ///< the search for the parameters of a formula or curve
  components, ///< a law with components: a partition of the response
  break_point ///< a break-point term: the changes at 0, the positions at several places along its column
};

/// \ingroup model_plans
/// \brief The starting value of a parameter of the law, or of a formula or curve.
struct planned_start {
  std::string parameter;                   ///< the parameter, such as `mu` or `mu.Asym`
  start_origin origin = start_origin::law; ///< where its value comes from
  bool operator==(const planned_start&) const = default;
};

/// \ingroup model_plans
/// \brief The options that change a number, with the values that the fit uses.
struct planned_options {
  /// The information in the determinant of the criterion.
  information_kind determinant_information = information_kind::observed;
  curvature_kind inner_curvature = curvature_kind::observed_else_expected;  ///< the curvature of the steps of the inner fit
  std::optional<kink_correction_kind> kink_correction;  ///< not set: no penalty with kinks, or chosen with the integral
  std::optional<kink_integral_kind> kink_integral;      ///< not set: no penalty with kinks, or chosen from their number
  int kink_orthant_limit = 3;                           ///< the most kinks for which the sum over orthants is used
  int integral_points = 0;                              ///< the points of each effect (adaptive_quadrature); 0: the Laplace approximation
  /// The least number of different values of the column before, between and after places common to all the rows.
  int least_distinct_values_per_segment = 3;
  int restarts = 1;                                     ///< the automatic starts of a law with components, each searched to its end
  /// The rule that chooses among candidate values, the default one when the options name none; not set: no candidates.
  std::optional<selection_rule> selection;
  std::optional<optimizers::any_optimizer_choice> inner_optimizer;     ///< not set: no inner fit
  std::optional<optimizers::smooth_optimizer_choice> outer_optimizer;  ///< not set: nothing is searched on a criterion
  bool operator==(const planned_options&) const = default;
};

/// \ingroup model_plans
/// \brief What the library decided for a model. Made by check().
struct model_plan {
  fit_route route = fit_route::marginal_criterion;           ///< what the fit maximizes
  std::string route_reason;                                  ///< why
  planned_law law;                                           ///< the compiled form of the law
  recursion_step_choice step = recursion_step_choice::none;  ///< the step of a recursion or chain
  std::vector<planned_link> links;                           ///< the links, in the order of the parameters of the law
  std::vector<planned_term> terms;                           ///< the role of every coefficient
  std::vector<planned_hyperparameter> hyperparameters;       ///< the hyperparameters
  std::vector<planned_count> counts;                         ///< what the model uses of the capacities
  std::vector<planned_start> starts;                         ///< where the starting values come from
  planned_options options;                                   ///< the options that change a number
  std::int64_t candidate_count = 0;                          ///< the combinations of candidate values; 0: there are none
  std::int64_t fit_count = 1;                                ///< the fits that fit() makes
  std::vector<std::string> remarks;                          ///< what the user should know and did not ask for
  std::vector<std::string> remark_codes;                     ///< a code for each of `remarks` (\ref model_error_codes)
  std::vector<std::int64_t> rows;                            ///< the rows used, from zero, as validate() returns them
  bool operator==(const model_plan&) const = default;
};

/// \ingroup model_plans
/// \brief Decides how a model would be fitted, without fitting it.
/// \param model The model.
/// \param data The table with its columns.
/// \param options The options of the fit.
/// \return The plan.
/// \throw laplace::model::model_validation_error With every error that validate() finds or, for a model without any, with
/// every reason for which this program cannot fit it.
/// \see validate(), find_compiled_form()
model_plan check(const model_description& model, const data_table& data, const fit_options& options = {});

/// \ingroup model_plans
/// \brief The units that a model needs and this program lacks, without the data.
///
/// They are those that check() would name, all at once. The names of columns and what only the data can tell are not checked.
/// \param model The model.
/// \return The names, as law_unit_name() gives them, that of the law first; empty when the program has them all.
/// \throw laplace::model::model_validation_error With every error of the description, and for a law in a form that has no unit.
std::vector<std::string> units_to_compile(const model_description& model);

}  // namespace laplace::model
