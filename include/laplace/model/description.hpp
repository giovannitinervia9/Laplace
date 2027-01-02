// The description of a model: the response and its law, an equation per parameter, the declared values, blocks of
// coefficients and recursions, and the options of a fit. Plain host data on the standard library alone: a description
// holds names and numbers, never the data, and is not checked here against the laws or the data that exist.
#pragma once

#include <cstdint>
#include <initializer_list>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include <laplace/engine/interval_request.hpp>
#include <laplace/model/distrib_description.hpp>
#include <laplace/model/terms.hpp>
#include <laplace/optimizers/optimizer_choice.hpp>

namespace laplace::model {

// ---------------------------------------------------------------- the response

/// \ingroup model_whole
/// \brief What is observed in a row.
enum class response_kind {
  columns,         ///< one column, or a vector of several
  interval,        ///< an interval that contains the value
  right_censored,  ///< a time, and whether the event happened or the value is larger
  left_censored,   ///< a time, and whether the event happened or the value is smaller
  box_cox,         ///< a column transformed by a Box-Cox map whose exponent is the parameter `exponent`
  yeo_johnson,     ///< a column transformed by a Yeo-Johnson map whose exponent is the parameter `exponent`
  joint            ///< several responses, each observed in its own way
};

/// \ingroup model_whole
/// \brief The response of a model. One name, or a list of names in braces, converts to it.
struct response_description {
  response_kind kind = response_kind::columns;  ///< what is observed
  /// interval: lower and upper end; censored: time and event; joint: the first column of each response; else the columns
  std::vector<std::string> columns;
  std::string entry_column;          ///< the value is observed only above this column; empty: no such limit
  std::string exit_column;           ///< the value is observed only up to this column, included; empty: no such limit
  std::map<std::string, std::string> fields;  ///< the columns of the data that the law asks for, by their name there
  std::vector<response_description> responses;  ///< joint: the responses, as joint_response() takes them; else empty

  response_description() = default;
  response_description(const char* column) : columns{std::string(column)} {}
  response_description(std::string column) : columns{std::move(column)} {}
  response_description(std::initializer_list<std::string> list) : columns(list) {}
  response_description(std::vector<std::string> list) : columns(std::move(list)) {}

  /// \brief Each row is observed only because its value exceeds a column (delayed entry).
  response_description& entry(std::string column) {
    entry_column = std::move(column);
    return *this;
  }
  /// \brief Each row is observed only because its value is not above a column (the column itself is included).
  response_description& exit(std::string column) {
    exit_column = std::move(column);
    return *this;
  }
  /// \brief Gives the column of a datum that the law asks for, for example `field("size", "n")` for a binomial.
  response_description& field(std::string name, std::string column) {
    fields.insert_or_assign(std::move(name), std::move(column));
    return *this;
  }
  bool operator==(const response_description&) const = default;
};

namespace detail_description {
inline response_description make_response(response_kind kind, std::vector<std::string> columns) {
  response_description r(std::move(columns));
  r.kind = kind;
  return r;
}
}  // namespace detail_description

/// \ingroup model_whole
/// \brief One column or a vector of columns, as an object on which entry(), exit() and field() can be called.
inline response_description column_response(column_list columns) {
  return detail_description::make_response(response_kind::columns, std::move(columns.names));
}
/// \ingroup model_whole
/// \brief The value lies between two columns; equal ends are an exact value.
inline response_description interval_response(std::string lower, std::string upper) {
  return detail_description::make_response(response_kind::interval, {std::move(lower), std::move(upper)});
}
/// \ingroup model_whole
/// \brief The value is `time` where `event` is true, and larger than `time` elsewhere.
inline response_description right_censored_response(std::string time, std::string event) {
  return detail_description::make_response(response_kind::right_censored, {std::move(time), std::move(event)});
}
/// \ingroup model_whole
/// \brief The value is `time` where `event` is true, and smaller than `time` elsewhere.
inline response_description left_censored_response(std::string time, std::string event) {
  return detail_description::make_response(response_kind::left_censored, {std::move(time), std::move(event)});
}
/// \ingroup model_whole
/// \brief The Box-Cox transform of a column, whose exponent is the parameter `exponent` of the model.
inline response_description box_cox_response(std::string column) {
  return detail_description::make_response(response_kind::box_cox, {std::move(column)});
}
/// \ingroup model_whole
/// \brief The Yeo-Johnson transform of a column, for values of any sign, whose exponent is the parameter `exponent` of the model.
inline response_description yeo_johnson_response(std::string column) {
  return detail_description::make_response(response_kind::yeo_johnson, {std::move(column)});
}
/// \ingroup model_whole
/// \brief Several responses, each observed in its own way, for a Gaussian copula.
///
/// Each is one column, as column_response(), or the two of interval_response(), right_censored_response() or
/// left_censored_response(). A response is named after its first column: `interval_response("low", "high")` is the response
/// `low`, and the parameters of its law are `low.mu` and so on. Without a censored response this is the same as
/// column_response() with the list of names, and a single response is that response.
/// \code
/// m.response(lm::joint_response({lm::column_response("cost"), lm::right_censored_response("time", "died")}),
///            lm::copula_distrib({lm::named_distrib("gamma1"), lm::named_distrib("weibull")}, lm::unstructured_correlation()));
/// \endcode
inline response_description joint_response(std::vector<response_description> responses) {
  if (responses.size() == 1) return std::move(responses.front());
  response_description r;
  bool plain = true;
  for (const response_description& one : responses) {
    r.columns.push_back(one.columns.empty() ? std::string() : one.columns.front());
    plain = plain && one == response_description(r.columns.back());
  }
  if (plain) return r;
  r.kind = response_kind::joint;
  r.responses = std::move(responses);
  return r;
}

// ---------------------------------------------------------------- what a model holds

/// \ingroup model_whole
/// \brief The equation of a parameter: a link and a sum of terms.
struct parameter_equation {
  std::optional<map_description> link;  ///< not set: the default link of the parameter
  std::optional<term_sum> terms;        ///< not set: a constant
  bool operator==(const parameter_equation&) const = default;
};

/// \ingroup model_whole
/// \brief The equations of a parameter of a law that may have components.
struct parameter_description {
  parameter_equation equation;                    ///< the equation, of every component that has none of its own
  bool per_component = false;                     ///< the components have the form of `equation`, each its coefficients
  std::map<int, parameter_equation> components;   ///< the equations of single components, counted from one
  bool operator==(const parameter_description&) const = default;
};

/// \ingroup model_whole
/// \brief One coordinate of a block, added by name.
struct block_coordinate {
  std::string name;                        ///< its name
  std::optional<distrib_description> law;  ///< its law, when it has one of its own
  bool operator==(const block_coordinate&) const = default;
};

/// \ingroup model_whole
/// \brief Options of block_handle::across_levels().
struct across_levels_options {
  std::string order;  ///< the column that orders the levels
};

/// \ingroup model_whole
/// \brief The dependence between the levels of a grouping.
struct across_levels_description {
  structure_description structure;  ///< the structure over the levels
  std::string order;                ///< the column that orders the levels; empty: none
  bool operator==(const across_levels_description&) const = default;
};

/// \ingroup model_whole
/// \brief What is said of a hyperparameter of a block: a setting, or an equation in columns of the grouping.
using block_hyper = std::variant<hyper_setting, term_sum>;

/// \ingroup model_whole
/// \brief Coefficients declared once, with a joint law, and placed in any equation.
///
/// With a grouping the block exists once per level (an effect group); without one it exists `copies` times. Its
/// coordinates are numbered by `size`, with the names "1", "2", ..., or named one by one.
struct coefficient_block {
  std::string by{};                                          ///< the grouping; empty: ordinary coefficients
  int size = 0;                                            ///< the number of coordinates; 0: they are named
  int copies = 1;                                          ///< without a grouping: the number of independent copies
  std::vector<block_coordinate> coordinates{};               ///< the named coordinates, in the order they were added
  std::optional<distrib_description> law{};                  ///< the joint law; not set: Gaussian, without restrictions
  std::optional<coupling_description> coupling{};            ///< what joins the laws of the named coordinates
  std::optional<across_levels_description> across_levels{};  ///< not set: the levels are independent
  std::map<std::string, block_hyper> hyper{};                ///< what is said of its hyperparameters, by name
  std::map<std::string, double> held_coefficients{};         ///< with flat_law(): the held values, by the label of the coefficient
  std::optional<coordinate_role> assigned_role{};            ///< the role of its coordinates, when chosen by the user
  bool operator==(const coefficient_block&) const = default;
};

/// \ingroup model_whole
/// \brief One level of a recursion: the state added to the equation of one parameter, and what moves it.
///
/// The level is moved by the score of its own parameter at lag 1 and by its own value at lag 1. An entry for the
/// parameter itself in `score_of` or in `level_of` replaces that default; an empty list of lags removes it.
struct recursion_level {
  std::map<std::string, std::vector<int>> score_of;  ///< the lags at which the score of a parameter moves the level
  std::map<std::string, std::vector<int>> level_of;  ///< the lags at which the level of a parameter moves the level
  term_sum inside;                                   ///< terms added inside the step, whose effect persists
  std::map<std::string, term_sum> coefficients;      ///< the equations of its coefficients, by name
  std::optional<recursion_start> start;              ///< its start, when it differs from the recursion's
  bool operator==(const recursion_level&) const = default;
};

/// \ingroup model_whole
/// \brief A recursion driven by scores, with levels in one or several parameters.
struct score_driven_recursion {
  std::string order;                              ///< the column that orders the rows
  std::string series;                             ///< the column that separates the series; empty: one series
  std::optional<double> scaling;                  ///< the power of the information by which the scores are divided
  std::optional<recursion_start> start{};           ///< where the levels begin
  std::map<std::string, recursion_level> levels{};  ///< the levels, by parameter
  bool zero_score_if_missing = false;  ///< keep a row whose response is missing, with a score of 0
  bool operator==(const score_driven_recursion&) const = default;
};

/// \ingroup model_whole
/// \brief Everything that a model_description holds.
///
/// What is addressed by name is kept by name, so the order in which the equations, the values, the blocks and the
/// recursions were written is not part of the model.
struct model_content {
  std::optional<response_description> response;             ///< the response
  std::optional<distrib_description> distrib;               ///< its law
  std::map<std::string, parameter_description> parameters;  ///< the parameters that have an equation or a link
  parameter_description component_weight;                   ///< the equations of the weights of the components
  std::map<std::pair<int, int>, term_sum> transitions;      ///< the equations of the transitions between states
  std::string weights;                                      ///< the column of the weights of the rows; empty: none
  std::map<std::string, term_sum> values;                   ///< the named values
  std::map<std::string, coefficient_block> blocks;          ///< the blocks of coefficients
  std::map<std::string, score_driven_recursion> recursions; ///< the recursions
  bool operator==(const model_content&) const = default;
};

class model_description;

namespace detail_description {
inline int counted_from_one(int k, const char* what) {
  if (k < 1)
    throw model_error(model_error_code::invalid_number, {},
                      std::string(what) + ": numbers are counted from one, not " + std::to_string(k));
  return k;
}
}  // namespace detail_description

// ---------------------------------------------------------------- handles

/// \ingroup model_whole
/// \brief One parameter of a model, to give it an equation: `m.parameter("mu") = intercept_term()`.
///
/// A handle edits the model that made it, not a copy of that model, and must not outlive it. Assigning one handle to
/// another does not compile.
class parameter_handle {
 public:
  parameter_handle(const parameter_handle&) = default;
  parameter_handle& operator=(const parameter_handle&) = delete;

  /// \brief Gives the equation its terms and keeps its link.
  void operator=(term_sum terms);
  /// \brief Gives the equation its link and returns the handle, so that the terms can follow.
  /// \throw laplace::model::model_error For the weights of the components, whose scale is fixed.
  parameter_handle link(map_description map) const;
  /// \brief The same form for every component, each with coefficients of its own.
  parameter_handle per_component() const { return {model_, name_, every_component}; }
  /// \brief The equation of component `k`, counted from one.
  /// \throw laplace::model::model_error If `k < 1`.
  parameter_handle component(int k) const {
    return {model_, name_, detail_description::counted_from_one(k, "component")};
  }
  /// \brief The parameter on its natural scale, after the link, as a term that other equations can read.
  /// \throw laplace::model::model_error For the weights of the components.
  plain_term value() const;

 private:
  friend class model_description;
  static constexpr int shared_equation = 0, every_component = -1;
  parameter_handle(model_description* model, std::optional<std::string> name, int component)
      : model_(model), name_(std::move(name)), component_(component) {}
  parameter_description& description() const;
  parameter_equation& equation() const;

  model_description* model_;
  std::optional<std::string> name_;  // not set: the weights of the components
  int component_;
};

/// \ingroup model_whole
/// \brief The equation of a transition between two states: `m.transition(1, 2) = intercept_term()`.
/// \see parameter_handle, for how long a handle is valid.
class equation_handle {
 public:
  equation_handle(const equation_handle&) = default;
  equation_handle& operator=(const equation_handle&) = delete;
  /// \brief Gives the transition its equation.
  void operator=(term_sum terms);

 private:
  friend class model_description;
  equation_handle(model_description* model, std::pair<int, int> key) : model_(model), key_(key) {}
  model_description* model_;
  std::pair<int, int> key_;
};

/// \ingroup model_whole
/// \brief A hyperparameter of a block, to give it a setting or an equation; either replaces what was there.
/// \see parameter_handle, for how long a handle is valid.
class hyper_handle {
 public:
  hyper_handle(const hyper_handle&) = default;
  hyper_handle& operator=(const hyper_handle&) = delete;
  /// \brief Gives the hyperparameter a setting.
  void operator=(hyper_setting setting);
  /// \brief Gives the hyperparameter an equation, in columns that are constant within a level of the grouping.
  void operator=(term_sum terms);

 private:
  friend class block_handle;
  hyper_handle(model_description* model, std::string block, std::string name)
      : model_(model), block_(std::move(block)), name_(std::move(name)) {}
  model_description* model_;
  std::string block_, name_;
};

/// \ingroup model_whole
/// \brief One copy of a block without a grouping; `[]` places one of its coordinates.
class block_copy_handle {
 public:
  /// \brief The coordinate numbered `k`, counted from one.
  /// \throw laplace::model::model_error If `k < 1`.
  block_coordinate_term operator[](int k) const {
    return (*this)[std::to_string(detail_description::counted_from_one(k, "coordinate"))];
  }
  /// \brief The coordinate with this name.
  block_coordinate_term operator[](const char* name) const { return (*this)[std::string(name)]; }
  /// \brief The coordinate with this name.
  block_coordinate_term operator[](const std::string& name) const {
    return detail_description::make_term<block_coordinate_term>(
        block_coordinate_content{.block = block_, .coordinate = name, .copy = copy_});
  }

 private:
  friend class block_handle;
  block_copy_handle(std::string block, int copy) : block_(std::move(block)), copy_(copy) {}
  std::string block_;
  int copy_;
};

/// \ingroup model_whole
/// \brief A declared block of coefficients: `[]` places one of its coordinates, the methods say its law.
/// \see parameter_handle, for how long a handle is valid; coefficient_block
class block_handle {
 public:
  /// \brief The coordinate numbered `k`, counted from one, as a term.
  /// \throw laplace::model::model_error If `k < 1`.
  block_coordinate_term operator[](int k) const { return whole()[k]; }
  /// \brief The coordinate with this name, as a term.
  block_coordinate_term operator[](const char* name) const { return whole()[name]; }
  /// \brief The coordinate with this name, as a term.
  block_coordinate_term operator[](const std::string& name) const { return whole()[name]; }
  /// \brief Copy `j` of a block without a grouping, counted from one.
  /// \throw laplace::model::model_error If there is no such copy.
  block_copy_handle copy(int j) const;

  /// \brief Adds a coordinate by name.
  /// \throw laplace::model::model_error If the block was declared with a size, or has a coordinate with this name.
  block_handle& coordinate(std::string name) { return add_coordinate({std::move(name), {}}); }
  /// \brief Adds a coordinate by name, with a law of its own.
  /// \throw laplace::model::model_error If the block was declared with a size, or has a coordinate with this name.
  block_handle& coordinate(std::string name, distrib_description law) {
    return add_coordinate({std::move(name), std::move(law)});
  }
  /// \brief Gives the coordinates of a level their joint law.
  block_handle& law(distrib_description law);
  /// \brief Joins the laws of the named coordinates.
  block_handle& joined_by(coupling_description coupling);
  /// \brief Makes the levels of the grouping depend on each other.
  block_handle& across_levels(structure_description structure, across_levels_options options = {});
  /// \brief Holds one coefficient of a block with flat_law(), by its label: the name of its coordinate, after "copy[j], " when the block has copies.
  block_handle& hold(std::string coefficient, double value);
  /// \brief Chooses the role of the coordinates.
  block_handle& role(coordinate_role role);
  /// \brief A hyperparameter of the block, by the name that its law gives it.
  hyper_handle hyper(std::string name) const { return {model_, name_, std::move(name)}; }

 private:
  friend class model_description;
  block_handle(model_description* model, std::string name) : model_(model), name_(std::move(name)) {}
  block_copy_handle whole() const { return {name_, 0}; }
  coefficient_block& block() const;
  block_handle& add_coordinate(block_coordinate coordinate);
  model_description* model_;
  std::string name_;
};

/// \ingroup model_whole
/// \brief One level of a declared recursion, to say what moves it.
/// \see parameter_handle, for how long a handle is valid; recursion_level
class recursion_level_handle {
 public:
  /// \brief The score of a parameter moves the level, at the given lags.
  /// \throw laplace::model::model_error If a lag is below 1.
  recursion_level_handle& score_of(std::string parameter, std::vector<int> lags) {
    level().score_of.insert_or_assign(std::move(parameter), checked(std::move(lags)));
    return *this;
  }
  /// \brief The past level of a parameter moves the level, at the given lags.
  /// \throw laplace::model::model_error If a lag is below 1.
  recursion_level_handle& level_of(std::string parameter, std::vector<int> lags) {
    level().level_of.insert_or_assign(std::move(parameter), checked(std::move(lags)));
    return *this;
  }
  /// \brief Adds terms inside the step: their effect persists in the rows that follow.
  recursion_level_handle& inside(const term_sum& terms) {
    level().inside = level().inside + terms;
    return *this;
  }
  /// \brief Gives an equation to a coefficient of the level, for example `kappa[1]`.
  recursion_level_handle& coefficient(std::string name, term_sum equation) {
    level().coefficients.insert_or_assign(std::move(name), std::move(equation));
    return *this;
  }
  /// \brief Gives the level a start that differs from the recursion's.
  recursion_level_handle& start(recursion_start start) {
    level().start = std::move(start);
    return *this;
  }

 private:
  friend class recursion_handle;
  recursion_level_handle(model_description* model, std::string recursion, std::string parameter)
      : model_(model), recursion_(std::move(recursion)), parameter_(std::move(parameter)) {}
  recursion_level& level() const;
  static std::vector<int> checked(std::vector<int> lags) {
    for (int lag : lags) detail_description::counted_from_one(lag, "lag");
    return lags;
  }
  model_description* model_;
  std::string recursion_, parameter_;
};

/// \ingroup model_whole
/// \brief A declared recursion: `[]` places the level of a parameter, level() says what moves it.
/// \see parameter_handle, for how long a handle is valid; score_driven_recursion
class recursion_handle {
 public:
  /// \brief The level of a parameter, added to the recursion if it is not there.
  recursion_level_handle level(std::string parameter) const;
  /// \brief Says where the levels begin.
  recursion_handle& start(recursion_start start);
  /// \brief The level of a parameter, as a term.
  plain_term operator[](const std::string& parameter) const {
    return detail_description::make_term<plain_term>(recursion_level_content{name_, parameter});
  }

 private:
  friend class model_description;
  recursion_handle(model_description* model, std::string name) : model_(model), name_(std::move(name)) {}
  model_description* model_;
  std::string name_;
};

// ---------------------------------------------------------------- the model

/// \ingroup model_whole
/// \brief Options of model_description::effects().
struct effects_options {
  std::string by{};  ///< the grouping
  int size = 0;    ///< the number of coordinates; 0: they are added by name
};
/// \ingroup model_whole
/// \brief Options of model_description::coefficients().
struct coefficients_options {
  int size = 0;    ///< the number of coordinates
  int copies = 1;  ///< the number of independent copies
};
/// \ingroup model_whole
/// \brief Options of model_description::score_driven().
struct score_driven_recursion_options {
  std::string order;              ///< the column that orders the rows
  std::string series{};             ///< the column that separates the series; empty: one series
  std::optional<double> scaling{};  ///< the power of the information by which the scores are divided
  bool zero_score_if_missing = false;  ///< keep a row whose response is missing, with a score of 0
};

/// \ingroup model_whole
/// \brief The description of a whole model.
///
/// \code{.cpp}
/// namespace lm = laplace::model;
/// lm::model_description m;
/// m.response("y", lm::named_distrib("gamma1"));
/// m.parameter("mu")  = lm::intercept_term() + lm::linear_term({"x1", "x2"});
/// m.parameter("phi") = lm::intercept_term() + lm::smooth_term("x1");
/// \endcode
///
/// It is a value: a copy is independent of the original, and two descriptions are compared with `==`.
/// \see description_text()
class model_description {
 public:
  /// \brief Says what is observed and its law, in place of what was there; returns the response, to add to it.
  response_description& response(response_description observed, distrib_description law) {
    content_.distrib = std::move(law);
    return content_.response.emplace(std::move(observed));
  }
  /// \brief A parameter of the law, by name.
  parameter_handle parameter(std::string name) { return {this, std::move(name), parameter_handle::shared_equation}; }
  /// \brief The weights of the components: one form for all of them.
  parameter_handle component_weight() { return {this, std::nullopt, parameter_handle::shared_equation}; }
  /// \brief The weight of component `k`, counted from one.
  /// \throw laplace::model::model_error If `k < 1`.
  parameter_handle component_weight(int k) { return component_weight().component(k); }
  /// \brief The transition from a state to another, counted from one.
  /// \throw laplace::model::model_error If a number is below 1.
  equation_handle transition(int from, int to) {
    return {this, {detail_description::counted_from_one(from, "transition"),
                   detail_description::counted_from_one(to, "transition")}};
  }
  /// \brief The column that multiplies the log-likelihood of each row.
  void weights(std::string column) { content_.weights = std::move(column); }

  /// \brief Declares a sum of terms with a name and returns the term that reads it.
  /// \throw laplace::model::model_error If a value with this name exists.
  plain_term value(std::string name, term_sum terms) {
    declare(content_.values, name, std::move(terms), "value");
    return detail_description::make_term<plain_term>(value_content{std::move(name)});
  }
  /// \brief Declares coefficients that exist once per level of a grouping.
  /// \throw laplace::model::model_error If a block with this name exists, the grouping is missing or the size is
  /// negative.
  block_handle effects(std::string name, effects_options options) {
    if (options.by.empty())
      throw model_error(model_error_code::missing_statement, {},
                        "effects \"" + name + "\": the grouping `by` is missing");
    if (options.size < 0)
      throw model_error(model_error_code::invalid_number, {}, "effects \"" + name + "\": the size is negative");
    declare(content_.blocks, name, {.by = std::move(options.by), .size = options.size}, "block");
    return {this, std::move(name)};
  }
  /// \brief Declares ordinary coefficients with a joint law.
  /// \throw laplace::model::model_error If a block with this name exists, or the size or the number of copies is below
  /// 1.
  block_handle coefficients(std::string name, coefficients_options options) {
    if (options.size < 1 || options.copies < 1)
      throw model_error(model_error_code::invalid_number, {},
                        "coefficients \"" + name + "\": the size and the copies must be at least 1");
    declare(content_.blocks, name, {.size = options.size, .copies = options.copies}, "block");
    return {this, std::move(name)};
  }
  /// \brief Declares a recursion driven by scores.
  /// \throw laplace::model::model_error If a recursion with this name exists.
  recursion_handle score_driven(std::string name, score_driven_recursion_options options) {
    declare(content_.recursions, name,
            {.order = std::move(options.order),
             .series = std::move(options.series),
             .scaling = options.scaling,
             .zero_score_if_missing = options.zero_score_if_missing},
            "recursion");
    return {this, std::move(name)};
  }

  /// \brief What the model holds.
  const model_content& content() const { return content_; }
  /// \brief What the model holds, to be changed.
  model_content& content() { return content_; }

  bool operator==(const model_description&) const = default;

 private:
  template <class T>
  static void declare(std::map<std::string, T>& where, const std::string& name, T what, const char* kind) {
    if (!where.emplace(name, std::move(what)).second)
      throw model_error(model_error_code::duplicate_name, {},
                        std::string("a ") + kind + " named \"" + name + "\" is declared already");
  }
  model_content content_;
};

// ---------------------------------------------------------------- definitions that need the model

inline parameter_description& parameter_handle::description() const {
  model_content& c = model_->content();
  return name_ ? c.parameters[*name_] : c.component_weight;
}
inline parameter_equation& parameter_handle::equation() const {
  parameter_description& d = description();
  return component_ > 0 ? d.components[component_] : d.equation;
}
inline void parameter_handle::operator=(term_sum terms) {
  equation().terms = std::move(terms);
  if (component_ <= 0) description().per_component = component_ == every_component;
}
inline parameter_handle parameter_handle::link(map_description map) const {
  if (!name_)
    throw model_error(model_error_code::not_applicable, {},
                      "component_weight: the scale of the weights is fixed, it takes no link");
  equation().link = std::move(map);
  if (component_ == every_component) description().per_component = true;
  return *this;
}
inline plain_term parameter_handle::value() const {
  if (!name_)
    throw model_error(model_error_code::not_applicable, {},
                      "component_weight: a weight cannot be read by another equation");
  return detail_description::make_term<plain_term>(parameter_value_content{*name_, component_ > 0 ? component_ : 0});
}

inline void equation_handle::operator=(term_sum terms) {
  model_->content().transitions.insert_or_assign(key_, std::move(terms));
}

inline void hyper_handle::operator=(hyper_setting setting) {
  model_->content().blocks.at(block_).hyper.insert_or_assign(name_, std::move(setting));
}
inline void hyper_handle::operator=(term_sum terms) {
  model_->content().blocks.at(block_).hyper.insert_or_assign(name_, std::move(terms));
}

inline coefficient_block& block_handle::block() const { return model_->content().blocks.at(name_); }
inline block_copy_handle block_handle::copy(int j) const {
  if (j < 1 || j > block().copies || !block().by.empty())
    throw model_error(model_error_code::invalid_number, {}, "block \"" + name_ + "\" has no copy " + std::to_string(j));
  return {name_, j};
}
inline block_handle& block_handle::add_coordinate(block_coordinate coordinate) {
  coefficient_block& b = block();
  if (b.size > 0)
    throw model_error(model_error_code::not_applicable, {},
                      "block \"" + name_ + "\" was declared with a size: its coordinates have numbers");
  for (const auto& c : b.coordinates)
    if (c.name == coordinate.name)
      throw model_error(model_error_code::duplicate_name, {},
                        "block \"" + name_ + "\" has a coordinate \"" + c.name + "\" already");
  b.coordinates.push_back(std::move(coordinate));
  return *this;
}
inline block_handle& block_handle::law(distrib_description law) {
  block().law = std::move(law);
  return *this;
}
inline block_handle& block_handle::joined_by(coupling_description coupling) {
  block().coupling = std::move(coupling);
  return *this;
}
inline block_handle& block_handle::across_levels(structure_description structure, across_levels_options options) {
  block().across_levels = across_levels_description{std::move(structure), std::move(options.order)};
  return *this;
}
inline block_handle& block_handle::hold(std::string coefficient, double value) {
  block().held_coefficients.insert_or_assign(std::move(coefficient), value);
  return *this;
}
inline block_handle& block_handle::role(coordinate_role role) {
  block().assigned_role = role;
  return *this;
}

inline recursion_level& recursion_level_handle::level() const {
  return model_->content().recursions.at(recursion_).levels[parameter_];
}
inline recursion_level_handle recursion_handle::level(std::string parameter) const {
  recursion_level_handle h(model_, name_, std::move(parameter));
  h.level();
  return h;
}
inline recursion_handle& recursion_handle::start(recursion_start start) {
  model_->content().recursions.at(name_).start = std::move(start);
  return *this;
}

// ---------------------------------------------------------------- options of a fit

/// \ingroup model_whole
/// \brief What a fit maximizes.
enum class fit_method {
  /// The marginal likelihood by the Laplace approximation. With one term of one or two break-points of each subject it is the
  /// restricted likelihood: the coefficients that feed the location are integrated too, where the default is maximum likelihood.
  marginal_laplace,
  penalized_likelihood  ///< the log-likelihood less the penalties
};
/// \ingroup model_whole
/// \brief The information whose determinant enters the marginal criterion.
enum class information_kind { observed, expected };
/// \ingroup model_whole
/// \brief The curvature of the steps of the inner fit.
enum class curvature_kind { observed, expected, observed_else_expected };
/// \ingroup model_whole
/// \brief The correction of the marginal criterion for a penalty with kinks.
enum class kink_correction_kind { none, cubic };
/// \ingroup model_whole
/// \brief The computation of the integral of a penalty with kinks.
enum class kink_integral_kind { orthant_sum, expectation_propagation };
/// \ingroup model_whole
/// \brief What is done with a row that has a missing value.
///
/// A row whose response alone is missing is kept under every rule by a model with hidden states, and by a score-driven recursion
/// with `zero_score_if_missing`; see \ref model_validation "Validation".
enum class missing_rule {
  refuse,        ///< an error
  drop_rows,     ///< a row with a missing value is dropped; with unstructured_structure(), one with a response stays
  keep_observed  ///< a vector response: a row with some components is kept, one with none is dropped; the rest as refuse
};
/// \ingroup model_whole
/// \brief Where a fit runs.
enum class device_kind { cpu, gpu };
/// \ingroup model_whole
/// \brief How one of the candidate values of a hyperparameter is chosen.
enum class selection_kind { cross_validation, information_criterion, marginal_criterion };

/// \ingroup model_whole
/// \brief Options of cross_validation().
struct cross_validation_options {
  int folds = 10;                   ///< the number of parts of the data
  std::string by{};                 ///< a factor whose levels are never divided between two parts; empty: none
  bool one_standard_error = false;  ///< the strongest value whose score is within one standard error of the best
};
/// \ingroup model_whole
/// \brief The rule that chooses among the values given with candidate_values().
struct selection_rule {
  selection_kind kind = selection_kind::cross_validation;  ///< the rule
  int folds = 0;                                           ///< cross-validation: the number of parts
  std::string criterion{};                                 ///< information criterion: its name
  std::string by{};                                        ///< cross-validation: the factor whose levels stay together
  bool one_standard_error = false;                         ///< cross-validation: the strongest value close to the best
  /// information criterion: the number of observations, as in fitted_model::information_criterion_table(); not set: its default
  std::optional<double> observations{};
  bool operator==(const selection_rule&) const = default;
};
/// \ingroup model_whole
/// \brief Chooses the value that predicts best the parts of the data left out one at a time.
inline selection_rule cross_validation(cross_validation_options options = {}) {
  return {selection_kind::cross_validation, options.folds, {}, std::move(options.by), options.one_standard_error, {}};
}
/// \ingroup model_whole
/// \brief Chooses the value with the smallest information criterion: `conditional_aic` or `conditional_bic`.
/// \param name The criterion, a row of fitted_model::information_criterion_table().
/// \param observations The number of observations that the same function takes: `conditional_bic` reads its logarithm, and
///   `conditional_aic` does not read it. Empty: the number of rows used, or the sum of their weights.
inline selection_rule information_criterion(std::string name, std::optional<double> observations = {}) {
  return {selection_kind::information_criterion, 0, std::move(name), {}, false, observations};
}
/// \ingroup model_whole
/// \brief Chooses the value with the best marginal criterion, the one by which hyperparameters are estimated.
inline selection_rule marginal_criterion_rule() { return {selection_kind::marginal_criterion}; }

/// \ingroup model_whole
/// \brief The starting value of one coefficient, on the scale of its equation, or of one estimated hyperparameter of a block,
/// on its natural scale.
struct start_value {
  std::string parameter;  ///< the parameter in whose equation it is
  std::string term;       ///< the identifier of its term
  std::string label;      ///< the label of the coefficient in the term, or the name of the hyperparameter
  double value = 0.0;     ///< the starting value
  bool operator==(const start_value&) const = default;
};

/// \ingroup model_whole
/// \brief The options of the fit of a model with a break-point term: the points that integrate the effects of a subject, the
/// places where the break-points start, and the intervals of their average positions.
struct break_point_fit_settings {
  int points = 4096;       ///< points of each subject at the end of the search; doubled while the estimates move
  int max_points = 16384;  ///< the most points of each subject
  double tolerance = 0.1;  ///< the largest numerical error of an estimate, in standard errors
  /// Places along the column from which each break-point starts; one more than the break-points of a term, if that is more.
  int places = 5;
  bool intervals = true;   ///< whether the average positions have an interval
  /// The statistic, the level and the budget of each search of the intervals.
  engine::interval_request interval{engine::lrt_statistic{}, 0.95, 30};
  /// Whether standard errors that depend on the choice of the points are computed again with more points, by maximum likelihood.
  bool refine_standard_errors = true;
  bool operator==(const break_point_fit_settings& o) const;
};

inline bool break_point_fit_settings::operator==(const break_point_fit_settings& o) const {
  if (points != o.points || max_points != o.max_points || tolerance != o.tolerance || places != o.places ||
      intervals != o.intervals || refine_standard_errors != o.refine_standard_errors || interval.level != o.interval.level ||
      interval.iteration_budget != o.interval.iteration_budget ||
      interval.statistic.index() != o.interval.statistic.index())
    return false;
  if (const auto* a = std::get_if<engine::wald_statistic>(&interval.statistic)) {
    const auto& b = std::get<engine::wald_statistic>(o.interval.statistic);
    return a->covariance == b.covariance && a->reference == b.reference;
  }
  return true;
}

/// \ingroup model_whole
/// \brief The integral of the effects of each group by Gauss-Hermite points around their mode.
///
/// It takes the place of the Laplace approximation, which is the default. It is for a model whose only integrated coefficients
/// are the effects of one grouping, one or two effects for each level. With two, the points are the pairs of the points of each.
struct adaptive_quadrature {
  std::optional<int> points;  ///< the points of each effect, from 3 to 100; not set: 15, and 9 with two effects for each level
  bool operator==(const adaptive_quadrature&) const = default;
};

/// \ingroup model_whole
/// \brief The options of a fit. What is not set is chosen by the library.
struct fit_options {
  std::optional<fit_method> method;                         ///< what is maximized
  std::optional<information_kind> determinant_information;  ///< the information in the determinant of the criterion
  std::optional<curvature_kind> inner_curvature;            ///< the curvature of the steps of the inner fit
  std::optional<kink_correction_kind> kink_correction;      ///< the correction for a penalty with kinks
  std::optional<kink_integral_kind> kink_integral;          ///< the integral of a penalty with kinks
  std::optional<int> kink_orthant_limit;                    ///< the most kinks for which the sum over orthants is used
  std::optional<adaptive_quadrature> integral;              ///< the integral of the effects by points; not set: by the Laplace approximation
  /// The optimizer of the inner fit, with its settings; not set: Newton, or proximal Newton when a penalty has kinks. Any other
  /// runs first, and Newton goes on from where it ended, down to `inner_tolerance`.
  std::optional<optimizers::any_optimizer_choice> inner_optimizer;
  /// The optimizer of the search over the criterion, with its settings; not set: Newton, and BFGS with break-points of each subject.
  std::optional<optimizers::smooth_optimizer_choice> outer_optimizer;
  std::optional<double> inner_tolerance;                    ///< the tolerance of the inner fit
  std::optional<double> outer_tolerance;                    ///< the tolerance of the search over the criterion
  std::optional<int> iteration_budget;                      ///< the most iterations
  std::vector<start_value> starts;                          ///< starting values given by the user
  std::optional<int> restarts;                              ///< the number of automatic starts
  std::optional<break_point_fit_settings> break_points;     ///< for a model with a break-point term
  /// For break-points at places common to all the rows, which divide the column in segments: the least number of different
  /// values of the column in each segment, that is before the first place, between two and after the last. Not set: 3.
  std::optional<int> least_distinct_values_per_segment;
  std::optional<selection_rule> selection;                  ///< the rule for candidate values; not set: the default of check()
  std::optional<missing_rule> missing;                      ///< what is done with missing values
  std::optional<std::uint64_t> memory_limit;                ///< the most memory, in bytes
  std::optional<std::uint64_t> seed;                        ///< the seed of the random numbers
  std::optional<int> threads;                               ///< the number of threads
  std::optional<device_kind> device;                        ///< where the fit runs
  bool operator==(const fit_options&) const = default;
};

// ---------------------------------------------------------------- text

/// \ingroup model_whole
/// \brief The number written under `format` in the texts of this version.
inline constexpr int description_format = 1;

/// \ingroup model_whole
/// \brief The canonical text of a model, as JSON.
///
/// Equal descriptions give the same bytes and different ones give different texts. What is at its default value is
/// left out.
/// \param model The description.
/// \return The text, without a final newline.
/// \throw laplace::model::model_error If a number of the description is NaN.
std::string description_text(const model_description& model);

/// \ingroup model_whole
/// \brief The canonical text of the options of a fit, as JSON, by the rules of description_text().
/// \throw laplace::model::model_error If a number of the options is NaN.
std::string fit_options_text(const fit_options& options);

/// \ingroup model_whole
/// \brief Reads a description from its text: the inverse of description_text().
///
/// It checks the form of the text and not the model, which is for validate(). A member that is left out has its default. An
/// infinity is written `"inf"` or `"-inf"`. Of a member written twice in one object the last one is read.
/// \param text The text.
/// \throw laplace::model::model_error For what is not JSON, for an unknown or a missing member, for a value of another kind
///   and for a newer format (code `invalid_text`). The error names the place, such as `parameters.mu.terms[2]`, where the
///   elements of an array are counted from zero.
model_description description_from_text(std::string_view text);

/// \ingroup model_whole
/// \brief Reads the options of a fit from their text: the inverse of fit_options_text(). An empty text gives the defaults.
/// \param text The text.
/// \throw laplace::model::model_error As description_from_text().
fit_options fit_options_from_text(std::string_view text);

}  // namespace laplace::model
