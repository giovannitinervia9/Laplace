// The object behind check(): the walk of validate() over a valid description, which this time counts exactly, gives every
// coefficient its role and refuses what the engine or the compiled laws do not do. Private to src/model.
//
// The members are defined in three units: model_plan.cpp (the law, its form, the parts that do not go together),
// plan_counts.cpp (the equations, linear predictors, nodes, recursions, memory) and plan_route.cpp (roles,
// hyperparameters, route, options, starts); plan_selection.cpp has the choice among candidate values.
#pragma once

#include <laplace/model/block_laws.hpp>
#include <laplace/model/model_plan.hpp>

#include "shared_rules.hpp"
#include "validate_checks.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace laplace::model::detail_plan {

// "1 coefficient", "2 coefficients"
inline std::string number_of(std::int64_t n, const char* what) {
  return std::to_string(n) + " " + what + (n == 1 ? "" : "s");
}

// What the engine holds beside the numbers of validate_checks.hpp (laplace/engine/); those that it names are compared with
// its constants by a test.
inline constexpr int structured_predictor_limit = 4;  // a recursion, a chain of 2 states
inline constexpr int long_chain_predictor_limit = 8;  // a chain of 3 or 4 states
inline constexpr int structured_parameter_limit = 8;  // the parameters of the law in these models
inline constexpr int vector_value_limit = 12;         // predictors under one parameter of a vector law
inline constexpr int long_chain_criterion_limit = 4;  // a chain with constant moves, of 2 states too: the same, on the criterion
inline constexpr int break_point_start_limit = 100;   // starts of a break-point fit
inline constexpr int joint_coefficient_limit = 16;    // several levels: coefficients of the step, and columns inside it
inline constexpr int joint_state_limit = 8;           // several levels: the sum of their largest lags
inline constexpr std::uint64_t default_memory = std::uint64_t{4} << 30;

inline std::string bytes_text(double bytes) {
  const char* const units[] = {"bytes", "kB", "MB", "GB", "TB"};
  int unit = 0;
  while (bytes >= 1000.0 && unit < 4) bytes /= 1000.0, ++unit;
  char buffer[32];
  std::snprintf(buffer, sizeof buffer, "%.3g %s", bytes, units[unit]);
  return buffer;
}

using detail_validate::check_place;
using detail_validate::for_each_inner_sum;

// A parameter of the law, or a copy of it, with the equation that feeds it.
struct law_row {
  std::string name;                         // "mu", "cost.mu", "mu[2]" with an equation per component
  std::string owner{};                      // of what the message counts: "`mu`", "the component weights"
  const parameter_equation* said = nullptr;  // its equation; null: it has none
  const described_parameter* parameter = nullptr;  // null: a weight
  bool location = false;
  bool own_scale = false;  // the law takes the free coordinate itself, without a node
  bool held = false;
  int component = 0;  // whose equation it is, when it is of one alone
  const term_sum* terms() const { return said && said->terms ? &*said->terms : nullptr; }
};

// How a law of coefficients is not smooth.
enum class kink_kind { none, finite, radial, cusp, no_density };

// why a law with such a kink is not on the marginal criterion; empty: it is
inline std::string off_criterion(kink_kind kind) {
  return kind == kink_kind::radial       ? "its kink is radial"
         : kind == kink_kind::no_density ? "it has no normalizing constant"
         : kind == kink_kind::cusp       ? "the slope of its kink may be infinite"
                                         : "";
}

class plan_check : public detail_validate::model_check {
 public:
  // `data` is null only for units()
  plan_check(const model_content& model, const data_table* data, const fit_options& options)
      : model_check(model, data, options.missing.value_or(missing_rule::refuse)), options_(options) {}
  model_plan make();
  std::vector<std::string> units();  // the steps of make() that choose the form of the law, which read no data

 private:
  // a term of a sum, with the equation that has its coefficients; a named value has its own, one for all its readers
  using placed = detail_shared::placed_term;
  // The terms that make a value, which is one value for all that read it. A null term is a constant that no equation wrote.
  using value_key = std::set<std::pair<std::string, const model_term*>>;
  struct counted_value { value_key key; std::set<value_key> predictors; };  // and the linear predictors it depends on

  void remark(const char* code, std::string text) {
    plan_.remarks.push_back(std::move(text)), plan_.remark_codes.push_back(code);
  }

  // ---- model_plan.cpp
  void find_parts();
  void choose_form();
  void refuse_combinations();
  void remark_unequal_steps();
  std::vector<placed> placed_terms(const term_sum& sum, const std::string& equation) const;
  bool is_constant(const term_sum& sum) const;
  bool has_component(component_kind kind) const;
  // a recursion written as a term is one with a single level, moved by its own past
  static std::map<std::string, recursion_level> levels_of(const score_driven_content& c, const std::string& parameter);

  // ---- plan_counts.cpp
  void find_rows();
  void choose_step();
  void check_step_of(const std::string& recursion, const std::map<std::string, recursion_level>& levels);
  void count();
  counted_value count_row(std::size_t row);
  counted_value count_sum(const term_sum& sum, const std::string& equation, bool of_parameter = false, bool argument = false);
  counted_value count_node(const placed& t);
  void check_positive(const placed& t);
  void count_predictor(const value_key& key);
  void count_link(const counted_value& value, const map_description& link);
  void count_coefficients(const placed& t);
  void count_ordinary(const std::string& term, std::int64_t coefficients);
  void add_count(const std::string& what, std::int64_t count, std::optional<std::int64_t> limit, std::string detail = {});
  void check_memory();
  std::int64_t levels_used(const std::string& factor);
  // the coefficients of a term outside groupings; those of a smooth once count() has said whether it keeps the constant
  std::int64_t coefficients_of(const placed& t);
  std::int64_t free_functions_of(const placed& t);  // of a smooth, one curve: those that its penalty leaves free; 0 for another term
  // how many of them have a shared name, and their coordinate in a term met before
  std::int64_t shared_elsewhere(const placed& t);
  void count_in_level(const std::string& factor, const std::string& column, std::int64_t coefficients);
  std::vector<std::size_t> first_rows(const std::string& order, const std::string& series);  // of each series, in the table
  bool is_start_of_levels(const std::vector<placed>& terms, const linear_content& c);  // one free start for each level of a factor
  bool keeps_stationary(const recursion_level& level, const std::string& parameter, bool declared) const;
  std::set<std::string> coefficients_read(const recursion_level& level, const std::string& parameter, bool declared) const;
  void check_level(const recursion_level& level, const std::string& parameter, bool declared, const std::string& order,
                   const std::string& series);
  void check_scores();
  void count_starts();  // of a model with a break-point term

  // ---- plan_route.cpp
  void find_locations(const term_sum& sum);
  void assign_roles();
  // the terms of a sum, whose coefficients are integrated when it feeds a location; `why` is said of those that are not
  void assign_sum(const term_sum& sum, const std::string& equation, bool location, const std::string& why);
  void assign_term(const placed& t, bool location, const std::string& why);
  void assign_flat_block(const std::string& name, const coefficient_block& b);
  void assign_step(const std::map<std::string, recursion_level>& levels);
  void add_role(const std::string& equation, const std::string& term, std::optional<coordinate_role> role,
                const std::string& reason, std::int64_t count, std::vector<std::string> coefficients = {});
  void read_law_of(const placed& t);
  // `b`: the block of the description, whose hyperparameters may have equations
  // `groups`: one copy of the law for each group of columns
  void read_law(const planned_hyperparameter& place, const block_description& block, const coefficient_block* b = nullptr,
                bool groups = false);
  void read_equation(planned_hyperparameter& h, const term_sum& equation, const check_place& at);
  void read_block(const std::string& name, const coefficient_block& b);
  void choose_likelihood();
  void choose_route();
  void check_kinks();
  void check_restricted_likelihood();
  void remark_break_points();
  void remark_common_break_points();
  void remark_slopes_without_line();
  bool is_equation_constant(const model_term& t) const;
  bool is_constant_on_criterion(const std::string& equation, const model_term& t) const;
  void remark_columns_not_centered();
  void assign_common_break_points(const placed& t, bool location, const std::string& why);
  void check_starts_of_places();
  void refuse_break_point_options();
  void check_numbers();
  void choose_options();
  void choose_optimizers();
  double integrated_coefficients();  // those of the inner fit, with the effects of every level
  void choose_starts();
  std::string part_without_expected() const;
  void choose_integral();

  // ---- plan_selection.cpp
  std::vector<const planned_hyperparameter*> with_candidates() const;  // the shared ones once
  bool compares_by_criterion() const;  // whether the marginal criterion chooses among candidate values
  selection_rule default_rule(const std::vector<const planned_hyperparameter*>& chosen) const;
  void check_selection();

  const fit_options& options_;
  model_plan plan_;

  bool recursion_ = false, chain_ = false, classes_ = false, vector_ = false, weights_ = false;
  const char* transform_ = nullptr;
  bool windowed_ = false;                      // the response is censored or has limits by row
  bool by_subject_ = false;                    // a break-point term has a place for each subject
  // with break-points of each subject: the coefficients that feed the location are integrated too
  // for the places common to all the rows; check_numbers() refuses a number below 1
  int least_values() const {
    return std::max(1, options_.least_distinct_values_per_segment.value_or(planned_options{}.least_distinct_values_per_segment));
  }
  bool restricted() const { return by_subject_ && options_.method == fit_method::marginal_laplace; }
  bool jump_integrated_ = false;               // a jump at a place common to all the rows has integrated coefficients
  int formulas_ = 0, value_smooths_ = 0, recursion_formulas_ = 0;
  std::vector<check_place> penalized_beside_;  // the terms with a law that are not effects of a grouping
  std::vector<std::pair<check_place, std::string>> without_points_;  // the laws of effects that points do not integrate, and why

  described_parameter exponent_;                       // of a transformed response, which is not in the law
  std::vector<law_row> rows_;
  std::map<std::size_t, counted_value> counted_rows_;
  std::string owner_;                                  // the row of the law whose equation is being counted
  std::set<value_key> predictors_, parameter_values_;  // of the second each feeds a parameter of its own
  std::vector<std::pair<std::string, int>> spent_;     // predictors by what spends them, in the order met
  std::map<std::pair<std::string, const model_term*>, counted_value> nodes_;  // formulas, curves and smooths of a value
  std::set<value_key> sums_;                           // the sums that contain a node
  std::set<value_key> positive_sums_;                  // those that contain positive effects, which have a node of their own
  std::set<std::pair<value_key, std::string>> links_;

  std::set<std::string> feeds_location_;       // the named values that reach a location
  std::set<std::string> blocks_in_locations_;  // "block[coordinate]", of those that reach a location
  std::set<std::string> shared_in_locations_;  // the shared names of the coefficients that reach a location
  std::set<std::string> curves_in_locations_, assigned_curves_, counted_curves_;  // the same for the shared curves, by name
  std::set<std::string> shared_assigned_, shared_counted_;  // the shared names that have their role, and those counted
  std::set<std::pair<std::string, const model_term*>> assigned_;  // the terms that have their role
  std::vector<placed> break_points_;           // the break-point terms, in the order met
  std::set<std::string> joined_done_;
  std::set<std::string> values_in_predictors_;  // the named values that the equations of the model read
  bool equations_ = false;                      // a hyperparameter has an equation
  bool data_grid_ = false;                      // candidate values are asked of the data
  std::int64_t ordinary_ = 0;                  // coefficients outside groupings
  std::pair<std::int64_t, std::string> largest_{0, {}};  // the term with most coefficients outside groupings
  std::map<std::string, std::int64_t> in_level_;          // coefficients in one level of each factor
  std::map<std::string, std::set<std::string>> level_columns_;  // the columns that name its levels, a grouping for each
  std::set<std::pair<std::string, const model_term*>> counted_terms_;  // whose coefficients were counted
  std::set<std::string> counted_blocks_;                               // the same, by block
  std::vector<placed> smooths_;                                        // of columns, counted when all equations are read
  std::vector<detail_shared::read_equation> read_equations_;           // in the order met
  std::vector<placed> without_constant_;                               // the smooths that lose it, once count() knows them
  std::pair<std::string, int> reader_;                  // the equation being counted, and its component if it is of one alone
  std::int64_t on_criterion_ = 0;              // coefficients on the criterion
  std::int64_t estimated_ = 0;                 // hyperparameters that are estimated, the shared ones once
  struct kinked { std::string law; kink_kind kind; check_place at; };
  std::vector<kinked> kinks_;
};

// check() without the refusal of a model that no compiled unit fits, for the tests of the plan of such a model
model_plan plan_without_units(const model_description& model, const data_table& data, const fit_options& options);

}  // namespace laplace::model::detail_plan
