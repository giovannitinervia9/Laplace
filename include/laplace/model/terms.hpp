// The terms of an equation: what `intercept_term() + smooth_term("x")` builds. Plain host data on the standard library
// alone: a term names columns, laws and other objects of the model, and nothing is checked here against the data.
#pragma once

#include <initializer_list>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <laplace/model/distrib_description.hpp>

namespace laplace::model {

/// \ingroup model_terms
/// \brief The names of one or several columns; built from one name or from a list in braces.
struct column_list {
  std::vector<std::string> names;  ///< the names, in order
  column_list(const char* name) : names{std::string(name)} {}
  column_list(std::string name) : names{std::move(name)} {}
  column_list(std::initializer_list<std::string> list) : names(list) {}
  column_list(std::vector<std::string> list) : names(std::move(list)) {}
  bool operator==(const column_list&) const = default;
};

/// \ingroup model_terms
/// \brief How a fit treats a coefficient that is not held.
enum class coordinate_role {
  integrated,   ///< it is integrated out of the criterion
  on_criterion  ///< the criterion is optimized over it
};
/// \ingroup model_terms
/// \brief coordinate_role::integrated.
inline constexpr coordinate_role integrated = coordinate_role::integrated;
/// \ingroup model_terms
/// \brief coordinate_role::on_criterion.
inline constexpr coordinate_role on_criterion = coordinate_role::on_criterion;

struct model_term;

/// \ingroup model_terms
/// \brief A sum of terms, what `+` between terms returns. One term converts to a sum by itself.
struct term_sum {
  std::vector<model_term> terms;  ///< the terms, in the order written
  // defined after model_term, which contains sums itself
  term_sum();
  term_sum(const model_term& term);
  term_sum(const term_sum&);
  term_sum(term_sum&&) noexcept;
  term_sum& operator=(const term_sum&);
  term_sum& operator=(term_sum&&) noexcept;
  ~term_sum();
  bool operator==(const term_sum& other) const;
};

// ---------------------------------------------------------------- options

/// \ingroup model_terms
/// \brief The columns that a factor is expanded into.
enum class factor_coding {
  treatment,  ///< one per level but the first, which is the reference
  sum,        ///< one per level but one, the coefficients of all the levels summing to zero
  full        ///< one per level
};

/// \ingroup model_terms
/// \brief The basis of a smooth.
enum class smooth_basis {
  bspline,  ///< B-splines
  cyclic,   ///< periodic B-splines
  fourier,  ///< sines and cosines
  legendre  ///< Legendre polynomials
};

/// \ingroup model_terms
/// \brief What the penalty of a smooth measures: the squared integral of a differential operator, or the differences of the
/// coefficients.
enum class smooth_penalty_kind { derivative, oscillator, harmonic, difference };

/// \ingroup model_terms
/// \brief The penalty of a smooth: the integral of the square of a differential operator applied to the curve, or the sum of
/// the squared differences of its coefficients.
/// \see derivative_penalty(), oscillator_penalty(), harmonic_penalty(), difference_penalty()
struct smooth_penalty {
  smooth_penalty_kind kind = smooth_penalty_kind::derivative;  ///< the operator
  int order = 0;                                               ///< derivative, difference: its order
  double period = 0.0;                                         ///< oscillator, harmonic: the period
  int harmonics = 0;                                           ///< oscillator, harmonic: the number of frequencies
  bool operator==(const smooth_penalty&) const = default;
};
/// \ingroup model_terms
/// \brief The derivative of the given order: polynomials of a lower degree are not penalized.
inline smooth_penalty derivative_penalty(int order) { return {smooth_penalty_kind::derivative, order, 0.0, 0}; }
/// \ingroup model_terms
/// \brief The differences of the given order, 1 to 3, between the coefficients of a B-spline or cyclic B-spline basis.
///
/// The knots are then equally spaced past the ends too, so polynomials of a degree below the order, up to that of the
/// pieces, are not penalized. The differences of a cyclic basis go around the period: only the constant is not penalized.
inline smooth_penalty difference_penalty(int order) { return {smooth_penalty_kind::difference, order, 0.0, 0}; }
/// \ingroup model_terms
/// \brief Sines and cosines of the given period and of its first `harmonics` frequencies are not penalized.
inline smooth_penalty oscillator_penalty(double period, int harmonics = 1) {
  return {smooth_penalty_kind::oscillator, 0, period, harmonics};
}
/// \ingroup model_terms
/// \brief As oscillator_penalty(), with the constant not penalized either.
inline smooth_penalty harmonic_penalty(double period, int harmonics = 1) {
  return {smooth_penalty_kind::harmonic, 0, period, harmonics};
}

/// \ingroup model_terms
/// \brief An interval of values. An end that is not given comes from the data; at least one is given.
struct value_range {
  std::optional<double> from{};  ///< the lower end
  std::optional<double> to{};    ///< the upper end
  bool operator==(const value_range&) const = default;
};
/// \ingroup model_terms
/// \brief Options of smooth_term(). What is not set is chosen by the library.
struct smooth_options {
  std::optional<smooth_basis> basis{};      ///< the basis
  std::optional<int> dimension{};           ///< the number of basis functions
  std::optional<int> degree{};              ///< the degree of the pieces of a spline
  std::optional<smooth_penalty> penalty{};  ///< the penalty
  std::optional<double> period{};           ///< the period of a cyclic or Fourier basis, which needs one
  std::optional<double> origin{};           ///< where a period starts; not set: at the smallest value of the data
  /// The interval of the basis, which holds the data; an end that is not set is their smallest or largest value.
  std::optional<value_range> range{};
  std::string by{};                         ///< a factor: one curve per level; a number: a coefficient that varies
  /// By a factor: one smoothing parameter for the curves of all the levels, not one per level.
  bool common_to_levels = false;
  hyper_settings hyper{};                   ///< the settings of its hyperparameters
  /// A name: the smooths that have it, each of its own column, are one curve with one set of coefficients and one smoothing parameter.
  /// They have the same options. Empty: the curve is of this term alone.
  std::string shared_curve{};
  bool operator==(const smooth_options&) const = default;
};
/// \ingroup model_terms
/// \brief One direction of a tensor product smooth.
struct smooth_margin {
  std::optional<smooth_basis> basis{};      ///< the basis
  std::optional<int> dimension{};           ///< the number of basis functions
  std::optional<int> degree{};              ///< the degree of the pieces of a spline
  std::optional<smooth_penalty> penalty{};  ///< the penalty
  std::optional<double> period{};           ///< the period of a cyclic or Fourier basis, which needs one
  std::optional<double> origin{};           ///< where a period starts; not set: at the smallest value of the data
  /// The interval of the basis, which holds the data; an end that is not set is their smallest or largest value.
  std::optional<value_range> range{};
  bool operator==(const smooth_margin&) const = default;
};
/// \ingroup model_terms
/// \brief Options of tensor_smooth_term().
struct tensor_smooth_options {
  std::vector<smooth_margin> margins{};  ///< one per column, in order; empty: chosen by the library
  /// One smoothing parameter for the sum of the penalties of the margins, not one per margin.
  bool common_to_margins = false;
  std::string by{};                      ///< as in smooth_options
  /// By a factor: one smoothing parameter for the curves of all the levels, not one per level.
  bool common_to_levels = false;
  hyper_settings hyper{};                ///< the settings of its hyperparameters
  bool operator==(const tensor_smooth_options&) const = default;
};
/// \ingroup model_terms
/// \brief Options of smooth_of_term().
struct smooth_of_term_options {
  std::optional<smooth_basis> basis{};      ///< the basis
  std::optional<int> dimension{};           ///< the number of basis functions
  std::optional<int> degree{};              ///< the degree of the pieces of a spline
  std::optional<smooth_penalty> penalty{};  ///< the penalty
  std::optional<value_range> range{};       ///< the interval that holds the argument, which no column can give
  std::string by{};                         ///< a numeric column that multiplies the curve; empty: none
  hyper_settings hyper{};                   ///< the settings of its hyperparameters
  bool operator==(const smooth_of_term_options&) const = default;
};
/// \ingroup model_terms
/// \brief Options of linear_term().
struct linear_term_options {
  std::optional<factor_coding> coding;  ///< the coding of the factors
  bool operator==(const linear_term_options&) const = default;
};
/// \ingroup model_terms
/// \brief Options of random_term().
struct random_term_options {
  std::optional<structure_description> structure{};  ///< the structure of the Gaussian law of the effects of a level
  std::optional<distrib_description> law{};          ///< the law of the effects of a level, in place of a Gaussian
  hyper_settings hyper{};                            ///< the settings of its hyperparameters
  bool operator==(const random_term_options&) const = default;
};
/// \ingroup model_terms
/// \brief Options of penalized_term().
struct penalized_term_options {
  std::vector<int> groups{};              ///< the group of each column, counted from one; empty: no groups
  std::vector<double> weights{};          ///< multiply the coefficients in the law: a ridge penalty carries their squares; empty: all one
  std::optional<int> difference_order{};  ///< the law applies to the differences of this order between coefficients
  bool centered = false;  ///< subtract the mean of each column, where this changes the fit; the constant is given back on the origin of the data
  bool operator==(const penalized_term_options&) const = default;
};

/// \ingroup model_terms
/// \brief A parameter of a formula or of a curve, with an equation of its own.
struct nonlinear_parameter {
  std::string name;                     ///< its name in the formula or in the curve
  term_sum equation;                    ///< its equation
  std::optional<map_description> link{};  ///< its link; not set: the identity in a formula, the curve's own in a curve
  std::optional<double> start{};          ///< its starting value, on the natural scale
  bool operator==(const nonlinear_parameter&) const = default;
};

/// \ingroup model_terms
/// \brief Where the state of a recursion begins.
enum class recursion_start_kind {
  stationary,  ///< at the level the recursion returns to
  given,       ///< at the values of a column
  free         ///< at a value with an equation of its own
};
/// \ingroup model_terms
/// \brief The start of a recursion.
/// \see stationary_start(), given_start(), free_start()
struct recursion_start {
  recursion_start_kind kind = recursion_start_kind::stationary;  ///< where the state begins
  std::string column;                                            ///< given: the column
  term_sum equation;                                             ///< free: the equation
  bool operator==(const recursion_start&) const = default;
};
/// \ingroup model_terms
/// \brief The state begins at the level that the recursion returns to.
inline recursion_start stationary_start() { return {}; }
/// \ingroup model_terms
/// \brief The state of each series begins at the value of a column.
inline recursion_start given_start(std::string column) {
  return {recursion_start_kind::given, std::move(column), {}};
}
/// \ingroup model_terms
/// \brief The state begins at a value to be estimated: one for all the series, one per series, or random.
inline recursion_start free_start(term_sum equation) { return {recursion_start_kind::free, {}, std::move(equation)}; }

/// \ingroup model_terms
/// \brief Options of score_driven_term().
struct score_driven_options {
  std::string order;                     ///< the column that orders the rows
  std::string series{};                    ///< the column that separates the series; empty: one series
  std::optional<int> score_lags{};         ///< how many past scores move the state
  std::optional<int> state_lags{};         ///< how many past states move the state
  std::optional<double> scaling{};         ///< the power of the information by which the score is divided
  std::optional<recursion_start> start{};  ///< where the state begins
  /// keep a row whose response is missing, with a score of 0: a convention, not the exact likelihood; without it such a
  /// row is refused
  bool zero_score_if_missing = false;
  bool operator==(const score_driven_options&) const = default;
};

/// \ingroup model_terms
/// \brief What changes at a break-point.
enum class break_point_change {
  slope,          ///< the slope
  jump,           ///< the level
  slope_and_jump  ///< both
};
/// \ingroup model_terms
/// \brief break_point_change::slope.
inline constexpr break_point_change slope_change = break_point_change::slope;
/// \ingroup model_terms
/// \brief break_point_change::jump.
inline constexpr break_point_change jump_change = break_point_change::jump;
/// \ingroup model_terms
/// \brief break_point_change::slope_and_jump.
inline constexpr break_point_change slope_and_jump_change = break_point_change::slope_and_jump;

/// \ingroup model_terms
/// \brief Options of break_point_term().
struct break_point_options {
  break_point_change kind = break_point_change::slope;  ///< what changes
  int count = 1;                                        ///< the number of break-points
  bool operator==(const break_point_options&) const = default;
};

// ---------------------------------------------------------------- contents

/// \ingroup model_terms
/// \brief Content of intercept_term().
struct intercept_content {
  bool operator==(const intercept_content&) const = default;
};
/// \ingroup model_terms
/// \brief Content of linear_term().
struct linear_content {
  std::vector<std::string> columns;  ///< the columns
  linear_term_options options;       ///< the options
  bool operator==(const linear_content&) const = default;
};
/// \ingroup model_terms
/// \brief Content of offset_term().
struct offset_content {
  std::string column;  ///< the column
  bool operator==(const offset_content&) const = default;
};
/// \ingroup model_terms
/// \brief Content of smooth_term().
struct smooth_content {
  std::string column;      ///< the column
  smooth_options options;  ///< the options
  bool operator==(const smooth_content&) const = default;
};
/// \ingroup model_terms
/// \brief Content of tensor_smooth_term().
struct tensor_smooth_content {
  std::vector<std::string> columns;  ///< the columns
  tensor_smooth_options options;     ///< the options
  bool operator==(const tensor_smooth_content&) const = default;
};
/// \ingroup model_terms
/// \brief Content of random_term().
struct random_content {
  std::string grouping;              ///< the factor whose levels have effects
  std::vector<std::string> columns;  ///< what each effect of a level multiplies; "1" is the constant
  random_term_options options;       ///< the options
  bool operator==(const random_content&) const = default;
};
/// \ingroup model_terms
/// \brief Content of penalized_term().
struct penalized_content {
  std::vector<std::string> columns;  ///< the columns, or a matrix of columns
  distrib_description law;           ///< the law of the coefficients
  penalized_term_options options;    ///< the options
  std::string joined_name;           ///< terms with the same non-empty name have one joint law, column by column
  bool operator==(const penalized_content&) const = default;
};
/// \ingroup model_terms
/// \brief Content of formula_term().
struct formula_content {
  std::string text;                             ///< the formula
  std::vector<nonlinear_parameter> parameters;  ///< its parameters; every other name of the text is a column
  bool operator==(const formula_content&) const = default;
};
/// \ingroup model_terms
/// \brief Content of curve_term().
struct curve_content {
  std::string name;                             ///< the name of the curve
  std::vector<std::string> columns;             ///< the columns it is a function of, in the order of the curve
  std::vector<nonlinear_parameter> parameters;  ///< the parameters that are given an equation
  bool operator==(const curve_content&) const = default;
};
/// \ingroup model_terms
/// \brief The reading of a named value of the model.
struct value_content {
  std::string value;  ///< the name of the value
  bool operator==(const value_content&) const = default;
};
/// \ingroup model_terms
/// \brief The reading of a parameter of the law, on its natural scale.
struct parameter_value_content {
  std::string parameter;  ///< the name of the parameter
  int component = 0;      ///< the component it is read from, counted from one; 0 where there are none
  bool operator==(const parameter_value_content&) const = default;
};
/// \ingroup model_terms
/// \brief The placement of one coordinate of a block of coefficients.
struct block_coordinate_content {
  std::string block;                     ///< the name of the block
  std::string coordinate;                ///< the name of the coordinate
  int copy = 0;                          ///< the copy of a block without a grouping, counted from one; 0: none named
  std::string index_column{};              ///< the column whose levels are read; empty: the grouping of the block
  std::vector<std::string> multipliers{};  ///< the columns that multiply the coordinate
  bool subtracted = false;               ///< the coordinate enters with a minus
  bool operator==(const block_coordinate_content&) const = default;
};
/// \ingroup model_terms
/// \brief The placement of one level of a declared recursion.
struct recursion_level_content {
  std::string recursion;  ///< the name of the recursion
  std::string level;      ///< the parameter whose level it is
  bool operator==(const recursion_level_content&) const = default;
};
/// \ingroup model_terms
/// \brief Content of smooth_of_term().
struct smooth_of_content {
  term_sum argument;               ///< the value that the curve is a function of
  smooth_of_term_options options;  ///< the options
  bool operator==(const smooth_of_content&) const = default;
};
/// \ingroup model_terms
/// \brief Content of score_driven_term().
struct score_driven_content {
  score_driven_options options;                  ///< the options
  std::map<std::string, term_sum> coefficients;  ///< the equations of its coefficients, by name
  bool operator==(const score_driven_content&) const = default;
};
/// \ingroup model_terms
/// \brief Content of break_point_term().
///
/// In the maps the key is the number of the break-point, counted from one, or 0 for an equation given to every one.
struct break_point_content {
  std::string column;                 ///< the column along which the change happens
  break_point_options options;        ///< the options
  std::map<int, term_sum> positions;  ///< the equations of the positions
  std::map<int, term_sum> changes;    ///< the equations of the changes
  std::map<int, term_sum> jumps;      ///< slope_and_jump: the equations of the jumps, `changes` being the slopes'
  bool operator==(const break_point_content&) const = default;
};

/// \ingroup model_terms
/// \brief The content of a term, one type per kind.
using term_content =
    std::variant<intercept_content, linear_content, offset_content, smooth_content, tensor_smooth_content,
                 random_content, penalized_content, formula_content, curve_content, value_content,
                 parameter_value_content, block_coordinate_content, recursion_level_content, smooth_of_content,
                 score_driven_content, break_point_content>;

/// \ingroup model_terms
/// \brief One term of an equation: its content and what is common to every kind.
struct model_term {
  term_content content;                                      ///< what the term is
  std::string identifier;                                    ///< the user's name for it; empty: none
  std::optional<coordinate_role> assigned_role;              ///< the role of its coefficients, when chosen by the user
  std::map<std::string, coordinate_role> coefficient_roles;  ///< the role of single coefficients, by label
  std::vector<double> held_values;                           ///< held: one value per coefficient, or one for all
  std::map<std::string, double> held_coefficients;           ///< single coefficients held, by label
  std::map<std::string, std::string> shared_coefficients{};  ///< by label, the name of the number that a coefficient is
  bool operator==(const model_term&) const = default;
};

inline term_sum::term_sum() = default;
inline term_sum::term_sum(const model_term& term) : terms{term} {}
inline term_sum::term_sum(const term_sum&) = default;
inline term_sum::term_sum(term_sum&&) noexcept = default;
inline term_sum& term_sum::operator=(const term_sum&) = default;
inline term_sum& term_sum::operator=(term_sum&&) noexcept = default;
inline term_sum::~term_sum() = default;
inline bool term_sum::operator==(const term_sum& other) const { return terms == other.terms; }

/// \ingroup model_terms
/// \brief The terms of `left` followed by those of `right`.
inline term_sum operator+(term_sum left, const term_sum& right) {
  left.terms.insert(left.terms.end(), right.terms.begin(), right.terms.end());
  return left;
}

// ---------------------------------------------------------------- typed terms

/// \ingroup model_terms
/// \brief The methods that every term has. They return the term itself, of its own type.
/// \tparam Self The type of the term. It adds methods and no data, so a term is a model_term without loss.
template <class Self>
struct term_with_methods : model_term {
  /// \brief Names the term; results and starting values address it by this name.
  Self& named(std::string name) {
    identifier = std::move(name);
    return self();
  }
  /// \brief Chooses the role of the coefficients of the term.
  Self& role(coordinate_role role) {
    assigned_role = role;
    return self();
  }
  /// \brief Chooses the role of one coefficient, by its label.
  Self& role(std::string coefficient, coordinate_role role) {
    coefficient_roles.insert_or_assign(std::move(coefficient), role);
    return self();
  }
  /// \brief Holds every coefficient of the term at one value.
  Self& hold(double value) { return hold(std::vector<double>{value}); }
  /// \brief Holds the coefficients of the term, one value for each.
  Self& hold(std::vector<double> values) {
    held_values = std::move(values);
    return self();
  }
  /// \brief Holds one coefficient, by its label.
  Self& hold(std::string coefficient, double value) {
    held_coefficients.insert_or_assign(std::move(coefficient), value);
    return self();
  }
  /// \brief Makes one coefficient, by its label, equal to every other one that is given the same name.
  ///
  /// The term is an intercept_term() or a linear_term(), in an equation of a parameter of the response; the others may be
  /// in the same equation or in another one. They are one number, with one role and one held value.
  Self& share(std::string coefficient, std::string name) {
    shared_coefficients.insert_or_assign(std::move(coefficient), std::move(name));
    return self();
  }

 private:
  Self& self() { return static_cast<Self&>(*this); }
};

/// \ingroup model_terms
/// \brief A term with the common methods only.
struct plain_term : term_with_methods<plain_term> {};

/// \ingroup model_terms
/// \brief What penalized_term() returns.
struct penalized_model_term : term_with_methods<penalized_model_term> {
  /// \brief Joins the term with the others that carry the same name: the coefficients of a column in all of them have
  ///        one joint law.
  penalized_model_term& joined(std::string name) {
    std::get<penalized_content>(content).joined_name = std::move(name);
    return *this;
  }
};

/// \ingroup model_terms
/// \brief One coordinate of a block placed in an equation.
struct block_coordinate_term : term_with_methods<block_coordinate_term> {
  /// \brief Reads the level named by another column in place of the row's own.
  block_coordinate_term& at(std::string index_column) {
    std::get<block_coordinate_content>(content).index_column = std::move(index_column);
    return *this;
  }
};

/// \ingroup model_terms
/// \brief What score_driven_term() returns.
struct score_driven_model_term : term_with_methods<score_driven_model_term> {
  /// \brief Gives an equation to a coefficient of the recursion, for example `kappa[1]`.
  score_driven_model_term& coefficient(std::string name, term_sum equation) {
    std::get<score_driven_content>(content).coefficients.insert_or_assign(std::move(name), std::move(equation));
    return *this;
  }
  /// \brief Says where the state begins.
  score_driven_model_term& start(recursion_start start) {
    std::get<score_driven_content>(content).options.start = std::move(start);
    return *this;
  }
};

/// \ingroup model_terms
/// \brief What break_point_term() returns.
///
/// Each method gives its equation to every break-point, or to the one numbered `k`, counted from one.
struct break_point_model_term : term_with_methods<break_point_model_term> {
  /// \brief The equation of the positions.
  break_point_model_term& position(term_sum equation) { return set(&break_point_content::positions, 0, equation); }
  /// \brief The equation of the position of break-point `k`.
  /// \throw laplace::model::model_error If there is no such break-point.
  break_point_model_term& position(int k, term_sum equation) {
    return set(&break_point_content::positions, checked(k), equation);
  }
  /// \brief The equation of the changes: of the slope, or of the level for a term of kind `jump`.
  break_point_model_term& change(term_sum equation) { return set(&break_point_content::changes, 0, equation); }
  /// \brief The equation of the change at break-point `k`.
  /// \throw laplace::model::model_error If there is no such break-point.
  break_point_model_term& change(int k, term_sum equation) {
    return set(&break_point_content::changes, checked(k), equation);
  }
  /// \brief The equation of the jumps that accompany the changes of slope.
  /// \throw laplace::model::model_error Unless the kind is `slope_and_jump`.
  break_point_model_term& jump(term_sum equation) {
    require_both();
    return set(&break_point_content::jumps, 0, equation);
  }
  /// \brief The equation of the jump at break-point `k`.
  /// \throw laplace::model::model_error Unless the kind is `slope_and_jump` and there is such a break-point.
  break_point_model_term& jump(int k, term_sum equation) {
    require_both();
    return set(&break_point_content::jumps, checked(k), equation);
  }

 private:
  using equations = std::map<int, term_sum>;
  break_point_content& data() { return std::get<break_point_content>(content); }
  int checked(int k) {
    if (k < 1 || k > data().options.count)
      throw model_error(model_error_code::invalid_number, {.column = data().column},
                        "break_point_term: there is no break-point " + std::to_string(k));
    return k;
  }
  void require_both() {
    if (data().options.kind != break_point_change::slope_and_jump)
      throw model_error(model_error_code::not_applicable, {.column = data().column},
                        "break_point_term: jump() is for the kind slope_and_jump; use change()");
  }
  break_point_model_term& set(equations break_point_content::* which, int k, term_sum& equation) {
    (data().*which).insert_or_assign(k, std::move(equation));
    return *this;
  }
};

namespace detail_description {
template <class Term, class Content>
Term make_term(Content content) {
  Term t;
  t.content = std::move(content);
  return t;
}
}  // namespace detail_description

/// \ingroup model_terms
/// \brief The constant of an equation.
inline plain_term intercept_term() { return detail_description::make_term<plain_term>(intercept_content{}); }

/// \ingroup model_terms
/// \brief One coefficient per column; a factor is expanded into the columns of its coding.
inline plain_term linear_term(column_list columns, linear_term_options options = {}) {
  return detail_description::make_term<plain_term>(linear_content{std::move(columns.names), options});
}

/// \ingroup model_terms
/// \brief A column added with coefficient one.
inline plain_term offset_term(std::string column) {
  return detail_description::make_term<plain_term>(offset_content{std::move(column)});
}

/// \ingroup model_terms
/// \brief A penalized curve of a column.
inline plain_term smooth_term(std::string column, smooth_options options = {}) {
  return detail_description::make_term<plain_term>(smooth_content{std::move(column), std::move(options)});
}

/// \ingroup model_terms
/// \brief A penalized surface over several columns, a tensor product of bases.
inline plain_term tensor_smooth_term(column_list columns, tensor_smooth_options options = {}) {
  return detail_description::make_term<plain_term>(
      tensor_smooth_content{std::move(columns.names), std::move(options)});
}

/// \ingroup model_terms
/// \brief Effects of the levels of a grouping: each level has one effect per element of `columns`, with a joint law.
/// \param grouping The factor.
/// \param columns What each effect multiplies: a column, or `"1"` for the constant.
/// \param options The options.
inline plain_term random_term(std::string grouping, column_list columns, random_term_options options = {}) {
  return detail_description::make_term<plain_term>(
      random_content{std::move(grouping), std::move(columns.names), std::move(options)});
}
/// \ingroup model_terms
/// \brief One effect per level of a grouping, added to the equation.
inline plain_term random_term(std::string grouping, random_term_options options) {
  return random_term(std::move(grouping), column_list("1"), std::move(options));
}
/// \ingroup model_terms
/// \brief One effect per level of a grouping, added to the equation.
inline plain_term random_term(std::string grouping) { return random_term(std::move(grouping), column_list("1")); }

/// \ingroup model_terms
/// \brief One coefficient per column, with a law that penalizes them.
inline penalized_model_term penalized_term(column_list columns, distrib_description law,
                                           penalized_term_options options = {}) {
  return detail_description::make_term<penalized_model_term>(
      penalized_content{std::move(columns.names), std::move(law), std::move(options), {}});
}

/// \ingroup model_terms
/// \brief A nonlinear function written as text.
/// \param text The formula.
/// \param parameters Its parameters, each with an equation; every other name of the text is a column of the data.
inline plain_term formula_term(std::string text, std::vector<nonlinear_parameter> parameters = {}) {
  return detail_description::make_term<plain_term>(formula_content{std::move(text), std::move(parameters)});
}

/// \ingroup model_terms
/// \brief A curve of the library by name, as a function of a column, or of two.
/// \param name The name of the curve.
/// \param columns The column; for `compartment1`, the dose and the time.
/// \param parameters The parameters that are given an equation; the others are constants.
inline plain_term curve_term(std::string name, column_list columns, std::vector<nonlinear_parameter> parameters = {}) {
  return detail_description::make_term<plain_term>(
      curve_content{std::move(name), std::move(columns.names), std::move(parameters)});
}

/// \ingroup model_terms
/// \brief A penalized curve of a value of the model.
inline plain_term smooth_of_term(term_sum argument, smooth_of_term_options options = {}) {
  return detail_description::make_term<plain_term>(smooth_of_content{std::move(argument), std::move(options)});
}

/// \ingroup model_terms
/// \brief A state that moves from a row to the next with the score of the parameter in whose equation it is written.
inline score_driven_model_term score_driven_term(score_driven_options options) {
  return detail_description::make_term<score_driven_model_term>(score_driven_content{std::move(options), {}});
}

/// \ingroup model_terms
/// \brief Changes of slope or of level along a column, at positions to be estimated.
///
/// With an effect of a grouping in the equations of the positions each subject has its own; without one the places are common to
/// all the rows (\ref model_break_points).
/// \throw laplace::model::model_error If `options.count < 1`.
inline break_point_model_term break_point_term(std::string column, break_point_options options = {}) {
  if (options.count < 1)
    throw model_error(model_error_code::invalid_number, {.column = column},
                      "break_point_term: the number of break-points must be at least 1");
  return detail_description::make_term<break_point_model_term>(
      break_point_content{std::move(column), options, {}, {}, {}});
}

/// \ingroup model_terms
/// \brief A column that multiplies a coordinate of a block.
struct column_reference {
  std::string name;  ///< the name of the column
};
/// \ingroup model_terms
/// \brief Names a column, to multiply a coordinate of a block by it.
inline column_reference column(std::string name) { return {std::move(name)}; }

/// \ingroup model_terms
/// \brief The coordinate multiplied by a column.
inline block_coordinate_term operator*(block_coordinate_term term, const column_reference& by) {
  std::get<block_coordinate_content>(term.content).multipliers.push_back(by.name);
  return term;
}
/// \ingroup model_terms
/// \brief The coordinate multiplied by a column.
inline block_coordinate_term operator*(const column_reference& by, block_coordinate_term term) {
  return std::move(term) * by;
}
/// \ingroup model_terms
/// \brief The coordinate with its sign changed.
inline block_coordinate_term operator-(block_coordinate_term term) {
  auto& c = std::get<block_coordinate_content>(term.content);
  c.subtracted = !c.subtracted;
  return term;
}
/// \ingroup model_terms
/// \brief A sum of terms minus one coordinate of a block.
inline term_sum operator-(term_sum left, block_coordinate_term right) {
  return std::move(left) + term_sum(-std::move(right));
}

namespace detail_description {

inline std::string joined(const std::vector<std::string>& names, const char* separator) {
  std::string s;
  for (const auto& n : names) s += (s.empty() ? "" : separator) + n;
  return s;
}
inline std::string with_by(const std::string& by) { return by.empty() ? "" : ", by = " + by; }

}  // namespace detail_description

/// \ingroup model_terms
/// \brief The identifier of a term: the user's name or, without one, a name made from the kind and the columns, for
///        example `smooth(times)`.
///
/// Two terms may have the same identifier: this function sees one term and does not make it unique in a model.
inline std::string term_identifier(const model_term& term) {
  if (!term.identifier.empty()) return term.identifier;
  using detail_description::joined;
  using detail_description::with_by;
  struct maker {
    std::string operator()(const intercept_content&) const { return "intercept"; }
    std::string operator()(const linear_content& c) const { return "linear(" + joined(c.columns, ", ") + ")"; }
    std::string operator()(const offset_content& c) const { return "offset(" + c.column + ")"; }
    std::string operator()(const smooth_content& c) const {
      return "smooth(" + c.column + with_by(c.options.by) + ")";
    }
    std::string operator()(const tensor_smooth_content& c) const {
      return "tensor_smooth(" + joined(c.columns, ", ") + with_by(c.options.by) + ")";
    }
    std::string operator()(const random_content& c) const {
      const bool constant = c.columns.size() == 1 && c.columns[0] == "1";
      return "random(" + c.grouping + (constant ? "" : ": " + joined(c.columns, ", ")) + ")";
    }
    std::string operator()(const penalized_content& c) const { return "penalized(" + joined(c.columns, ", ") + ")"; }
    std::string operator()(const formula_content& c) const { return "formula(" + c.text + ")"; }
    std::string operator()(const curve_content& c) const { return "curve(" + c.name + ", " + joined(c.columns, ", ") + ")"; }
    std::string operator()(const value_content& c) const { return c.value; }
    std::string operator()(const parameter_value_content& c) const {
      return "value(" + c.parameter + (c.component ? "[" + std::to_string(c.component) + "]" : "") + ")";
    }
    std::string operator()(const block_coordinate_content& c) const {
      std::string s = c.block + (c.copy ? "[" + std::to_string(c.copy) + "]" : "") + "[" + c.coordinate + "]";
      if (!c.index_column.empty()) s += ".at(" + c.index_column + ")";
      for (const auto& m : c.multipliers) s += " * " + m;
      return s;
    }
    std::string operator()(const recursion_level_content& c) const { return c.recursion + "[" + c.level + "]"; }
    std::string operator()(const smooth_of_content& c) const {
      std::vector<std::string> parts;
      for (const auto& t : c.argument.terms) parts.push_back(term_identifier(t));
      return "smooth_of(" + joined(parts, " + ") + ")";
    }
    std::string operator()(const score_driven_content& c) const { return "score_driven(" + c.options.order + ")"; }
    std::string operator()(const break_point_content& c) const { return "break_point(" + c.column + ")"; }
  };
  return std::visit(maker{}, term.content);
}

}  // namespace laplace::model
