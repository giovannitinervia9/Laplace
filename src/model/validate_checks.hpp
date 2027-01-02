// The checks behind validate(): one object that walks a description, collects what is wrong and, with data, reads the
// columns that the description names. Private to src/model.
//
// The members are defined in four units: validate_law.cpp (the response, its law, the settings of parameters),
// validate_terms.cpp (equations, values, blocks, recursions, counts), validate_identify.cpp (terms that share a function)
// and validate_data.cpp (missing values and the checks that read the columns).
#pragma once

#include <laplace/model/data_table.hpp>
#include <laplace/model/description.hpp>
#include <laplace/model/distrib_catalogue.hpp>

#include <cstdint>
#include <functional>
#include <initializer_list>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace laplace::model::detail_validate {

// What the engine holds (laplace/engine/, laplace/distrib/); a test compares these numbers with the constants there. The
// first three are those of a law of one response; that of a vector is limited by its linear predictors alone, and each
// of its parameters takes one.
inline constexpr int law_parameter_limit = 32;
inline constexpr int predictor_limit = 32;
inline constexpr int node_limit = 8;
inline constexpr int vector_predictor_limit = 250;
inline constexpr int grouping_limit = 4;
inline constexpr int formula_input_limit = 8;
inline constexpr int vector_response_limit = 32;
inline constexpr int copula_limit = 16;
inline constexpr int interval_response_limit = 3;  // of a copula in one row: discrete, censored or at a point of mass
inline constexpr int graph_limit = 16;
inline constexpr int atom_limit = 6;
inline constexpr int component_limit = 6;
inline constexpr int hidden_state_limit = 4;
inline constexpr int term_lag_limit = 4;
inline constexpr int recursion_lag_limit = 8;
inline constexpr int recursion_level_limit = 4;
inline constexpr int spline_degree_limit = 10;
inline constexpr int operator_order_limit = 6;  // of the penalty of a smooth
inline constexpr int active_function_limit = 32;  // of the basis of a smooth of a value, at one point

// Where the walk is, for the messages and for what depends on the place of a term.
struct check_place {
  std::string where;           // the beginning of a sentence: "parameter `mu`, term `smooth(x)`"
  std::string parameter{};     // of model_error_place
  std::string term{};          // of model_error_place
  bool of_parameter = false;   // the terms are those of the equation of a parameter, not of a part of a term
};

// The values that a law can take: an interval whose ends may or may not belong to it.
struct value_interval {
  double lower = 0.0, upper = 0.0;
  bool with_lower = false, with_upper = false;
  bool integers = false;
  bool contains(double v) const;
  std::string text() const;  // "numbers above 0", "integers from 0 on"
};

class model_check {
 public:
  model_check(const model_content& model, const data_table* data, missing_rule missing)
      : m_(model), data_(data), missing_(missing) {}
  // The rows kept, from zero; empty without data. Throws a model_validation_error if anything was found.
  std::vector<std::int64_t> run();

 protected:
  // ---- what was found
  void refuse(model_error_code code, const check_place& at, const std::string& sentence, std::string remedy = {},
              model_error_place where = {});
  // Runs `call` and records the model_error it throws, with the place in front; whether it threw none.
  bool attempt(const check_place& at, const std::function<void()>& call);

  // ---- validate_law.cpp
  void check_response();
  bool check_joined_responses(const response_description& r);
  void check_law();
  bool check_law_properties(const distrib_description& law, const check_place& at, value_interval& values);
  void check_components(const component_description& c);
  void check_law_settings(const distrib_description& law, const std::vector<std::string>& coordinates,
                          const check_place& at);
  void check_setting(const std::string& name, const hyper_setting& setting, const check_place& at);
  void check_settings(const hyper_settings& settings, const check_place& at);
  void check_two_settings(const hyper_settings& of_law, const std::string& name, const hyper_setting& other,
                          const check_place& at);
  bool check_map(const map_description& map, const check_place& at);
  void check_block_law(const distrib_description& law, const check_place& at);
  void check_structure(const structure_description& s, const std::vector<std::string>& coordinates,
                       const check_place& at);
  void check_order(const std::string& order, const std::string& series, const check_place& at);
  bool has_parameter_table() const { return !table_.empty(); }
  std::vector<const described_parameter*> rows_of(const std::string& name) const;
  std::vector<std::string> parameter_names() const;
  int component_count() const;

  // ---- validate_terms.cpp
  void check_equations();
  void check_parameter(const std::string& name, const parameter_description& p);
  void check_equation(const parameter_equation& e, const described_parameter* target, const check_place& at);
  // `of_rows`: the data see the constant of the sum, so that this can tell apart the constants of the values it reads
  void check_sum(const term_sum& sum, const check_place& at, bool of_rows = true);
  void check_repeated(const std::string& column, const std::vector<const model_term*>& who, const term_sum& sum,
                      const check_place& at, bool of_rows);
  // by term, the equations where it stands, with the multiple
  using equations_by_term = std::map<const model_term*, std::map<const term_sum*, double>>;
  static bool any_undetermined(const equations_by_term& all, const std::vector<const model_term*>& who);
  static constexpr const char* not_told_apart = ", and the other equations do not tell the coefficients apart";
  static bool stands_in(const term_sum& sum, const model_term* t);
  std::string name_in(const term_sum& sum, const model_term* t) const;  // the term, and the value it is of
  const std::string& value_of(const model_term* t) const;
  bool is_free_number(const model_term& t) const;
  void check_term(const model_term& term, const check_place& at);
  void check_term_statements(const model_term& term, const check_place& at);
  void check_definitions();
  void check_block(const std::string& name, const coefficient_block& block);
  void check_block_hyper(const coefficient_block& block, const std::string& name, const block_hyper& said,
                         const check_place& at);
  void check_recursion(const std::string& name, const score_driven_recursion& r);
  void check_recursion_start(const recursion_start& start, const check_place& at);
  void check_joined_terms();
  // the parameters whose equations have the terms joined by a name, in the order of the law; empty when one term is elsewhere
  std::vector<std::string> joined_equations(const std::string& name) const;
  // what is said of the coefficients of a term that have a shared name, and what the uses of a name have in common
  void check_shared_statements(const model_term& term, const check_place& at);
  void check_shared_names();
  bool stands_in_copies(const check_place& at) const;
  void check_shared_curve(const smooth_content& c, const model_term& t, const check_place& at);
  // refuses a shared coefficient in an equation that is not of a parameter of the response
  void refuse_shared(const term_sum& sum, const check_place& at);
  void check_cycles();
  void check_unused();
  void check_combinations();
  void check_counts();

  void check(const intercept_content&, const model_term&, const check_place&) {}
  void check(const linear_content& c, const model_term& t, const check_place& at);
  void check(const offset_content& c, const model_term& t, const check_place& at);
  void check(const smooth_content& c, const model_term& t, const check_place& at);
  void check(const tensor_smooth_content& c, const model_term& t, const check_place& at);
  void check(const random_content& c, const model_term& t, const check_place& at);
  void check(const penalized_content& c, const model_term& t, const check_place& at);
  void check(const formula_content& c, const model_term& t, const check_place& at);
  void check(const curve_content& c, const model_term& t, const check_place& at);
  void check(const value_content& c, const model_term& t, const check_place& at);
  void check(const parameter_value_content& c, const model_term& t, const check_place& at);
  void check(const block_coordinate_content& c, const model_term& t, const check_place& at);
  void check(const recursion_level_content& c, const model_term& t, const check_place& at);
  void check(const smooth_of_content& c, const model_term& t, const check_place& at);
  void check(const score_driven_content& c, const model_term& t, const check_place& at);
  void check(const break_point_content& c, const model_term& t, const check_place& at);
  void check_basis(const smooth_margin& s, const check_place& at, bool surface = false);
  void check_basis_statements(const smooth_margin& s, const check_place& at);
  void check_by(const std::string& by, bool common_to_levels, const check_place& at);
  // the labels of the coefficients of these columns, numbers and matrices, which the data have
  std::vector<std::string> column_labels(const std::vector<std::string>& columns) const;
  // a precision given in the data against the coordinates of one copy of the law
  void check_known_precision(const std::string& matrix, const std::vector<std::string>& coordinates, const check_place& at);
  void check_labels_differ(const std::vector<std::string>& columns, const check_place& at);
  void check_nonlinear_parameters(const std::vector<nonlinear_parameter>& parameters, const check_place& at);

  // the terms of a sum, with the named values replaced by their terms
  std::vector<const model_term*> expanded(const term_sum& sum) const;
  // every column that a sum reads, through the named values and the sums inside its terms
  std::set<std::string> columns_read(const term_sum& sum) const;

  // ---- validate_identify.cpp
  // refuses the terms of a sum that contain the same function without a penalty, and the same term twice
  void check_shared_functions(const std::vector<const model_term*>& terms, const term_sum& sum, const check_place& at,
                              bool of_rows);
  // records the unpenalized coefficients of a sum, when the model has a flat block
  void record_free_coefficients(const std::vector<const model_term*>& terms, const check_place& at);
  // refuses any coefficient of a flat block that is a linear combination of the other unpenalized coefficients
  void check_flat_blocks();
  // on the rows kept: enough values of the column for the powers of it that the penalty leaves free; `with_effect` says
  // that the factor of the curves has coefficients of its own in the equation
  void check_free_powers(const smooth_content& c, bool with_effect, const check_place& at);

  // ---- validate_data.cpp
  // Records that a column is read; whether it exists and has one of the kinds. Without data it is always so.
  bool use_column(const std::string& name, std::initializer_list<column_kind> kinds, const check_place& at);
  bool use_numeric(const std::string& name, const check_place& at);
  bool use_factor(const std::string& name, const check_place& at);
  std::optional<std::int64_t> width_of(const std::vector<std::string>& columns) const;
  void find_kept_rows();
  void check_gaps();
  void check_finite();
  void check_response_values();
  // one response against the values of its law, whose points of mass are `atoms`
  void check_observed_values(const response_description& r, const std::string& law, const value_interval& values,
                             const std::vector<atom_description>& atoms, const check_place& at);
  void check_vector_response();
  void check_event_count();
  bool margin_has_point(std::size_t k, double y) const;  // `y` is a point of mass of the margin k of a copula
  void check_weights_column();
  void check_order_values(const std::string& order, const std::string& series, const check_place& at);
  void check_constant_within(const std::string& column, const std::string& grouping, const check_place& at);
  void check_varies(const std::string& column, const check_place& at, const std::string& why);
  void check_ends(const value_range& range, const std::string& what, const check_place& at);
  void check_in_range(const std::string& column, const value_range& range, const check_place& at);
  // the numbers of a column by rows: the entries of a matrix, the codes of a factor
  const std::vector<double>& numbers(const std::string& column);

  const model_content& m_;
  const data_table* data_;
  missing_rule missing_;
  std::vector<model_error> found_;

  const distrib_catalogue_entry* entry_ = nullptr;  // the law of the response; null when it is not known
  std::vector<std::string> coordinates_;            // of a vector response
  bool choices_ = false;                            // the response is a factor, whose labels are the coordinates
  std::vector<described_parameter> table_;          // its parameters, the held ones included
  std::vector<described_parameter> free_;           // its parameters without the held ones
  std::vector<value_interval> values_;              // the values of the response, one per margin of a copula
  std::map<std::string, std::pair<hyper_setting, std::string>> shared_;  // by shared name: setting and place

  std::vector<std::string> columns_;               // the columns read, in the order met, the response apart
  std::set<std::string> groupings_;                // the factors that take a grouping of the engine
  std::map<std::string, std::set<std::string>> read_through_;  // by grouping: the columns of `at()` that name its levels
  std::set<std::string> values_read_, coordinates_placed_, levels_placed_;
  std::map<std::string, std::pair<const penalized_content*, int>> joined_;
  // by shared name: the terms and labels that have it, what is said of the first, and whether one use is enough
  struct shared_coefficient {
    std::set<std::pair<const model_term*, std::string>> uses;
    std::optional<double> held;
    std::optional<coordinate_role> role;
    check_place first;
    bool copied = false;
  };
  std::map<std::string, shared_coefficient> shared_names_;
  struct shared_curve {
    const model_term* first;
    check_place place;
    std::set<const model_term*> uses;
    bool copied;  // one term in the equations of all the components, or of all the columns of the response
  };
  std::map<std::string, shared_curve> shared_curves_;
  std::vector<std::pair<std::string, std::string>> orders_;  // order and series of the recursions and chains
  bool with_smooth_of_ = false, with_break_point_ = false, with_recursion_ = false, with_kinks_ = false;
  // the coefficients without a penalty, each by its (equation, function) with the multiple; only when a block is flat
  std::map<std::string, std::map<std::pair<std::string, std::map<std::string, int>>, double>> free_coefficients_;

  // by function (a column; empty: the constant) and term with a free coefficient of it, the equations where it stands
  std::map<std::string, equations_by_term> equations_of_;
  equations_by_term whole_terms_;  // the same for whole terms: smooths, surfaces and random effects
  std::vector<std::function<void()>> when_all_are_known_;  // the checks that read these two

  std::vector<std::function<void()>> on_rows_;  // the checks that read the rows kept, run last
  std::vector<std::int64_t> kept_;              // the rows without a missing value, from zero
  std::map<std::string, std::vector<double>> numbers_;
  bool rows_may_have_gaps() const;  // a row is used when one component of its response is there
  bool goes_on_without_response() const;  // a series passes through a row whose response is missing
  bool lacks_response(std::int64_t row);  // every column of the response is missing there
};

// The sums inside a term: the equations of the parameters of a formula or curve, the argument of a smooth, and so on.
void for_each_inner_sum(const model_term& term, const std::function<void(const term_sum&)>& f);
// Every sum of a model that has terms on the rows, each once: the equations of the parameters, of the weights of the components
// and of the moves between hidden states, the named values, the recursions, and the sums inside the terms of all of them. Not
// the equations of the hyperparameters of a block, which read columns of a grouping.
void for_each_sum(const model_content& model, const std::function<void(const term_sum&)>& f);
// The names of a formula that are not followed by a parenthesis, each once, in order; `pi` is a number.
std::vector<std::string> formula_names(const std::string& text);

}  // namespace laplace::model::detail_validate
