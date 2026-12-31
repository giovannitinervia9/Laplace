// The description of a law: its name, the properties stated on it, the structures and correlations of vector laws, the
// maps used as links, and the state of a hyperparameter. Plain host data on the standard library alone: a name is not
// checked here against the laws that exist.
#pragma once

#include <concepts>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <laplace/distrib/ordinal_comparison.hpp>
#include <laplace/model/model_error.hpp>

namespace laplace::model {

// ---------------------------------------------------------------- hyperparameters

/// \ingroup model_laws
/// \brief What a fit does with one hyperparameter.
enum class hyper_state {
  estimate,   ///< it is estimated
  hold,       ///< it is held at a given number
  candidates  ///< a fit is made at each of the given numbers, and one is chosen by a stated rule
};

/// \ingroup model_laws
/// \brief `count` values from `from` to `to`, equally spaced in the logarithm, both ends included.
struct log_spaced_values {
  double from = 0.0;  ///< the first value, positive
  double to = 0.0;    ///< the last value
  int count = 0;      ///< how many values
  bool operator==(const log_spaced_values&) const = default;
};

/// \ingroup model_laws
/// \brief A grid that the data place: from the weakest penalty at which a whole block of coefficients is zero, down to
/// that strength times `ratio`, equally spaced in the logarithm. Made by grid_from_data().
struct data_spaced_values {
  int count = 50;       ///< how many values
  double ratio = 1e-3;  ///< the last strength over the first, between 0 and 1
  bool operator==(const data_spaced_values&) const = default;
};

/// \ingroup model_laws
/// \brief The setting of one hyperparameter: its state, its numbers on the natural scale and the name it is shared by.
///
/// The natural scale is that of the quantity itself (a standard deviation, a correlation, a rate).
/// \see estimate_value(), hold_value(), candidate_values(), shared()
struct hyper_setting {
  hyper_state state = hyper_state::estimate;  ///< what the fit does with it
  std::vector<double> values;                 ///< hold: one number; candidates: the list, empty when a grid is set
  std::optional<log_spaced_values> grid;      ///< candidates given by log_grid()
  std::string shared_name;                    ///< settings with the same non-empty name are one hyperparameter
  std::optional<data_spaced_values> data_grid{};  ///< candidates given by grid_from_data()

  /// \brief Gives the setting a name; two settings with the same name are one hyperparameter.
  hyper_setting& shared(std::string name) {
    shared_name = std::move(name);
    return *this;
  }
  bool operator==(const hyper_setting&) const = default;
};

/// \ingroup model_laws
/// \brief Settings by the name of the hyperparameter.
using hyper_settings = std::map<std::string, hyper_setting>;

/// \ingroup model_laws
/// \brief The hyperparameter is estimated.
inline hyper_setting estimate_value() { return {}; }

/// \ingroup model_laws
/// \brief The hyperparameter is held at `value`, on the natural scale.
inline hyper_setting hold_value(double value) { return {hyper_state::hold, {value}, {}, {}}; }

/// \ingroup model_laws
/// \brief The hyperparameter is chosen among `values`, on the natural scale.
inline hyper_setting candidate_values(std::vector<double> values) {
  return {hyper_state::candidates, std::move(values), {}, {}};
}

/// \ingroup model_laws
/// \brief The hyperparameter is chosen among the values of a grid made by log_grid().
// a template, so that a list in braces is always read as a list of values
template <std::same_as<log_spaced_values> Grid>
hyper_setting candidate_values(Grid grid) {
  return {hyper_state::candidates, {}, grid, {}};
}

/// \ingroup model_laws
/// \brief The hyperparameter is chosen among the values of a grid that the data place, made by grid_from_data().
///
/// Only the strength of `lasso`, `elastic_net`, `scad`, `mcp`, `group_lasso`, `laplace1`, `laplace2` and `enet` takes it.
template <std::same_as<data_spaced_values> Grid>
hyper_setting candidate_values(Grid grid) {
  return {hyper_state::candidates, {}, {}, {}, grid};
}

/// \ingroup model_laws
/// \brief A grid of `count` values from `from` to `to`, equally spaced in the logarithm.
/// \throw laplace::model::model_error Unless `0 < from < to` and `count >= 2`.
inline log_spaced_values log_grid(double from, double to, int count) {
  if (!(from > 0.0) || !(to > from) || count < 2)
    throw model_error(model_error_code::invalid_number, {}, "log_grid: needs 0 < from < to and at least 2 values");
  return {from, to, count};
}

/// \ingroup model_laws
/// \brief A grid of `count` values from the weakest penalty that sets the whole block to zero, down to that strength
/// times `ratio`.
/// \throw laplace::model::model_error Unless `0 < ratio < 1` and `count >= 2`.
inline data_spaced_values grid_from_data(int count = 50, double ratio = 1e-3) {
  if (!(ratio > 0.0 && ratio < 1.0) || count < 2)
    throw model_error(model_error_code::invalid_number, {}, "grid_from_data: needs 0 < ratio < 1 and at least 2 values");
  return {count, ratio};
}

/// \ingroup model_laws
/// \brief An estimated hyperparameter shared by every setting that carries the same name.
inline hyper_setting shared(std::string name) { return estimate_value().shared(std::move(name)); }

// ---------------------------------------------------------------- maps

/// \ingroup model_laws
/// \brief A scalar map by name, used as the link of an equation or as the transformation of a variable.
struct map_description {
  std::string name;             ///< the name of the map
  std::vector<double> numbers;  ///< the constants of the map, in the order of its function's arguments
  bool operator==(const map_description&) const = default;
};

/// \ingroup model_laws
/// \brief \f$v\f$.
inline map_description identity_map() { return {"identity", {}}; }
/// \ingroup model_laws
/// \brief \f$\log v\f$, for \f$v > 0\f$.
inline map_description log_map() { return {"log", {}}; }
/// \ingroup model_laws
/// \brief \f$e^v\f$.
inline map_description exp_map() { return {"exp", {}}; }
/// \ingroup model_laws
/// \brief \f$\log(v / (1 - v))\f$, for \f$0 < v < 1\f$.
inline map_description logit_map() { return {"logit", {}}; }
/// \ingroup model_laws
/// \brief \f$\Phi^{-1}(v)\f$, the quantile function of the standard Gaussian, for \f$0 < v < 1\f$.
inline map_description probit_map() { return {"probit", {}}; }
/// \ingroup model_laws
/// \brief \f$\tan(\pi (v - 1/2))\f$, for \f$0 < v < 1\f$.
inline map_description cauchit_map() { return {"cauchit", {}}; }
/// \ingroup model_laws
/// \brief \f$\log(-\log(1 - v))\f$, for \f$0 < v < 1\f$.
inline map_description cloglog_map() { return {"cloglog", {}}; }
/// \ingroup model_laws
/// \brief \f$-\log(-\log v)\f$, for \f$0 < v < 1\f$.
inline map_description loglog_map() { return {"loglog", {}}; }
/// \ingroup model_laws
/// \brief \f$1 / v\f$, for \f$v > 0\f$.
inline map_description inverse_map() { return {"inverse", {}}; }
/// \ingroup model_laws
/// \brief \f$1 / v^2\f$, for \f$v > 0\f$.
inline map_description inverse_sq_map() { return {"inverse_sq", {}}; }
/// \ingroup model_laws
/// \brief \f$\sqrt{v}\f$, for \f$v > 0\f$.
inline map_description sqrt_map() { return {"sqrt", {}}; }
/// \ingroup model_laws
/// \brief \f$\operatorname{atanh} v\f$, for \f$-1 < v < 1\f$.
inline map_description atanh_map() { return {"atanh", {}}; }
/// \ingroup model_laws
/// \brief \f$\operatorname{asinh} v\f$.
inline map_description asinh_map() { return {"asinh", {}}; }
/// \ingroup model_laws
/// \brief \f$(v - a) / b\f$, \f$a\f$ the location and \f$b \ne 0\f$ the scale.
inline map_description affine_map(double location, double scale) { return {"affine", {location, scale}}; }
/// \ingroup model_laws
/// \brief \f$v^p\f$, for \f$v > 0\f$, \f$p \ne 0\f$ the exponent.
inline map_description power_map(double exponent) { return {"power", {exponent}}; }
/// \ingroup model_laws
/// \brief \f$\log(e^{s v} - 1) / s\f$, for \f$v > 0\f$, \f$s > 0\f$ the sharpness.
inline map_description softplus_map(double sharpness) { return {"softplus", {sharpness}}; }
/// \ingroup model_laws
/// \brief \f$\log(v - a) - \log(b - v)\f$, for \f$a < v < b\f$, \f$a\f$ the lower and \f$b\f$ the upper end.
inline map_description bounded_map(double lower, double upper) { return {"bounded", {lower, upper}}; }
/// \ingroup model_laws
/// \brief \f$\log(v - a)\f$, for \f$v > a\f$, \f$a\f$ the lower end.
inline map_description lower_bounded_map(double lower) { return {"lower_bounded", {lower}}; }
/// \ingroup model_laws
/// \brief \f$-\log(b - v)\f$, for \f$v < b\f$, \f$b\f$ the upper end.
inline map_description upper_bounded_map(double upper) { return {"upper_bounded", {upper}}; }
/// \ingroup model_laws
/// \brief The Box-Cox map \f$(v^p - 1) / p\f$, for \f$v > 0\f$, \f$p\f$ the exponent.
inline map_description box_cox_map(double exponent) { return {"box_cox", {exponent}}; }
/// \ingroup model_laws
/// \brief The Yeo-Johnson map with the given exponent.
inline map_description yeo_johnson_map(double exponent) { return {"yeo_johnson", {exponent}}; }

// ---------------------------------------------------------------- structures

/// \ingroup model_laws
/// \brief A covariance, precision or correlation structure by name.
struct structure_description {
  std::string name;                                ///< the name of the structure
  int order = 0;                                   ///< random walk: the order of the differences
  int factors = 0;                                 ///< factor structure: the number of factors
  std::vector<std::pair<int, int>> edges{};          ///< graph correlation: pairs of variables, counted from one
  std::string matrix{};                              ///< known precision: the name of a matrix of the data
  /// the one correlation of a scaled, common_scale or correlation_inverse structure; empty otherwise
  std::vector<structure_description> correlation{};
  bool operator==(const structure_description&) const = default;
};

/// \ingroup model_laws
/// \brief A covariance matrix without restrictions.
inline structure_description unstructured_structure() { return {.name = "unstructured"}; }
/// \ingroup model_laws
/// \brief A diagonal covariance matrix, one variance per coordinate.
inline structure_description diagonal_structure() { return {.name = "diagonal"}; }
/// \ingroup model_laws
/// \brief Loadings on `factors` common factors plus a diagonal.
/// \throw laplace::model::model_error If `factors < 1`.
inline structure_description factor_structure(int factors) {
  if (factors < 1)
    throw model_error(model_error_code::invalid_number, {},
                      "factor_structure: the number of factors must be at least 1");
  return {.name = "factor", .factors = factors};
}
/// \ingroup model_laws
/// \brief One standard deviation per coordinate, with the given correlation.
inline structure_description scaled_structure(structure_description correlation) {
  structure_description s{.name = "scaled"};
  s.correlation.push_back(std::move(correlation));
  return s;
}
/// \ingroup model_laws
/// \brief The same variance for every coordinate, and no covariance.
inline structure_description scaled_identity_structure() { return {.name = "scaled_identity"}; }
/// \ingroup model_laws
/// \brief One standard deviation common to all coordinates, with the given correlation.
inline structure_description common_scale_structure(structure_description correlation) {
  structure_description s{.name = "common_scale"};
  s.correlation.push_back(std::move(correlation));
  return s;
}
/// \ingroup model_laws
/// \brief The matrix whose inverse has ones on its diagonal and is proportional, row by row and column by column, to
/// the inverse of the given correlation.
///
/// With \f$C\f$ the correlation and \f$D\f$ the diagonal matrix of the square roots of the diagonal of \f$C^{-1}\f$,
/// the matrix is \f$D C D\f$. It has the parameters of \f$C\f$ and no scale. In the laws of a block whose
/// matrix is a precision it can be given to scaled_structure() and common_scale_structure(), whose scales are then the
/// standard deviations of the coordinates.
inline structure_description correlation_inverse_structure(structure_description correlation) {
  structure_description s{.name = "correlation_inverse"};
  s.correlation.push_back(std::move(correlation));
  return s;
}
/// \ingroup model_laws
/// \brief A random walk: independent differences of the given order between consecutive coordinates.
/// \throw laplace::model::model_error If `order < 1`.
inline structure_description random_walk_structure(int order) {
  if (order < 1)
    throw model_error(model_error_code::invalid_number, {}, "random_walk_structure: the order must be at least 1");
  return {.name = "random_walk", .order = order};
}
/// \ingroup model_laws
/// \brief A precision proportional to a matrix of the data, whose rows are matched by label; without labels, those of a
/// penalized term are in the order of its columns.
inline structure_description known_precision(std::string matrix) {
  return {.name = "known_precision", .matrix = std::move(matrix)};
}
/// \ingroup model_laws
/// \brief A correlation matrix without restrictions.
inline structure_description unstructured_correlation() { return {.name = "unstructured_correlation"}; }
/// \ingroup model_laws
/// \brief The correlation of an autoregression of order one.
inline structure_description ar1_correlation() { return {.name = "ar1_correlation"}; }
/// \ingroup model_laws
/// \brief The same correlation for every pair of coordinates.
inline structure_description compound_symmetry_correlation() { return {.name = "compound_symmetry_correlation"}; }
/// \ingroup model_laws
/// \brief One correlation per distance between two coordinates.
inline structure_description toeplitz_correlation() { return {.name = "toeplitz_correlation"}; }
/// \ingroup model_laws
/// \brief A correlation that is zero outside the given pairs of variables, counted from one.
/// \throw laplace::model::model_error If an index is below 1.
inline structure_description graph_correlation(std::vector<std::pair<int, int>> edges) {
  for (const auto& e : edges)
    if (e.first < 1 || e.second < 1)
      throw model_error(model_error_code::invalid_number, {}, "graph_correlation: variables are counted from one");
  return {.name = "graph_correlation", .edges = std::move(edges)};
}

/// \ingroup model_laws
/// \brief What joins several laws in one: a copula by name and its correlation.
struct coupling_description {
  std::string name;                   ///< the name of the copula
  structure_description correlation;  ///< its correlation
  bool operator==(const coupling_description&) const = default;
};

/// \ingroup model_laws
/// \brief The Gaussian copula with the given correlation.
inline coupling_description gaussian_coupling(structure_description correlation) {
  return {"gaussian", std::move(correlation)};
}
/// \ingroup model_laws
/// \brief The Student t copula with the given correlation. Its degrees of freedom are the parameter `nu` of the law.
///
/// It joins the margins of a response, or the laws of the coefficients of a block, whose hyperparameter `nu` it adds.
inline coupling_description student_coupling(structure_description correlation) {
  return {"student", std::move(correlation)};
}

// ---------------------------------------------------------------- properties of a law

/// \ingroup model_laws
/// \brief Constant bounds of a truncated law, on the scale of the variable.
///
/// `above` and `below` exclude the bound, `from` and `to` include it: a Poisson without its zero is `{.above = 0}`.
struct truncation_bounds {
  std::optional<double> above{};  ///< values strictly greater than this
  std::optional<double> from{};   ///< values from this on, included
  std::optional<double> below{};  ///< values strictly smaller than this
  std::optional<double> to{};     ///< values up to this, included
  bool operator==(const truncation_bounds&) const = default;
};

/// \ingroup model_laws
/// \brief How a point of mass enters a law.
enum class atom_kind {
  inflated,  ///< mass added to the mass that the law gives to the point
  adjusted   ///< the whole mass of the point, the law being used for the other values
};

/// \ingroup model_laws
/// \brief A point of mass added to a law.
struct atom_description {
  atom_kind kind = atom_kind::inflated;  ///< how it enters
  double point = 0.0;                    ///< where it is
  bool operator==(const atom_description&) const = default;
};

/// \ingroup model_laws
/// \brief How the component that generates a row is drawn.
enum class component_kind {
  mixture,         ///< row by row
  latent_classes,  ///< once per level of a grouping
  hidden_states    ///< by a Markov chain along an order
};

/// \ingroup model_laws
/// \brief The law of the first state of a chain.
enum class chain_initial_law {
  uniform,  ///< the same probability for every state
  free      ///< probabilities to be estimated
};

/// \ingroup model_laws
/// \brief The first state of a chain has the uniform law on the states.
constexpr chain_initial_law uniform_initial() { return chain_initial_law::uniform; }
/// \ingroup model_laws
/// \brief The first state of a chain has probabilities of its own, to be estimated.
constexpr chain_initial_law free_initial() { return chain_initial_law::free; }

/// \ingroup model_laws
/// \brief Options of distrib_description::latent_classes().
struct latent_classes_options {
  std::string by;  ///< the grouping whose levels belong to one class each
};

/// \ingroup model_laws
/// \brief Options of distrib_description::hidden_states().
struct hidden_states_options {
  std::string order;                                       ///< the column that orders the rows
  std::string series{};                                      ///< the column that separates the chains; empty: one chain
  chain_initial_law initial = chain_initial_law::uniform;  ///< the law of the first state
};

/// \ingroup model_laws
/// \brief Several components of one law, and how the component of a row is drawn.
struct component_description {
  component_kind kind = component_kind::mixture;           ///< how the component is drawn
  int count = 0;                                           ///< the number of components
  std::string by{};                                          ///< latent classes: the grouping
  std::string order{};                                       ///< hidden states: the column that orders the rows
  std::string series{};                                      ///< hidden states: the column that separates the chains
  chain_initial_law initial = chain_initial_law::uniform;  ///< hidden states: the law of the first state
  bool operator==(const component_description&) const = default;
};

/// \ingroup model_laws
/// \brief What an ordinal law compares.
using distrib::ordinal_comparison;

/// \ingroup model_laws
/// \brief Options of ordinal_distrib().
struct ordinal_options {
  ordinal_comparison type = ordinal_comparison::cumulative;  ///< the probabilities that the linear predictors give
  map_description link = logit_map();  ///< the link: logit, probit, cauchit, cloglog or loglog
  bool reverse = false;                ///< the complement of each probability is modelled instead
  bool operator==(const ordinal_options&) const = default;
};

/// \ingroup model_laws
/// \brief A law by name, with the properties stated on it.
///
/// The methods state properties, not a nesting: the order in which they are called has no meaning, except for the
/// order of the atoms. Bounds and atoms are on the scale of the variable. The law of a response, of a block of
/// coefficients and of one coordinate of a block are all described by this type.
/// \see named_distrib()
struct distrib_description {
  std::string name;                                // the name of the law
  std::string matrix;                              // quadratic law: the name of a matrix of the data
  hyper_settings parameters;                       // the settings of the parameters named so far
  std::optional<structure_description> structure;  // vector laws
  std::vector<distrib_description> margins;        // copula: the law of each coordinate
  std::optional<coupling_description> coupling;    // copula: what joins the margins
  std::optional<map_description> transformation;   // the response is map(X), with X under the named law
  std::optional<truncation_bounds> truncation;     // constant bounds
  std::vector<atom_description> atoms;             // points of mass, in the order given
  std::optional<component_description> components; // several components of this law
  std::map<std::string, map_description> links;    // law of coefficients: the links of the parameters named here
  std::string reference;                           // of a law of shares: the coordinate that the others are compared to; empty: the last
  std::optional<ordinal_options> ordinal;          // the ordinal law; not set: its defaults

  /// \brief Holds a parameter at a value, on the natural scale.
  distrib_description& hold(std::string parameter, double value) {
    return hyper(std::move(parameter), hold_value(value));
  }
  /// \brief Gives a parameter a setting, in place of the one it had.
  distrib_description& hyper(std::string parameter, hyper_setting setting) {
    parameters.insert_or_assign(std::move(parameter), std::move(setting));
    return *this;
  }
  /// \brief Gives a parameter of a law of coefficients its link, in place of the default one.
  ///
  /// The parameter is estimated, and its equation is written, on the scale of the link. The parameters of a response take
  /// their link in their equation instead: parameter_handle::link().
  distrib_description& link(std::string parameter, map_description map) {
    links.insert_or_assign(std::move(parameter), std::move(map));
    return *this;
  }
  /// \brief Restricts the law to constant bounds.
  /// \throw laplace::model::model_error If called twice, without a bound, or with two bounds on one side.
  distrib_description& truncated(truncation_bounds bounds) {
    if (truncation) refuse(model_error_code::contradictory_statement, "truncated", "the law is truncated already");
    if (bounds == truncation_bounds{}) refuse(model_error_code::missing_statement, "truncated", "no bound is given");
    if (bounds.above && bounds.from)
      refuse(model_error_code::contradictory_statement, "truncated", "give either `above` or `from`");
    if (bounds.below && bounds.to)
      refuse(model_error_code::contradictory_statement, "truncated", "give either `below` or `to`");
    truncation = bounds;
    return *this;
  }
  /// \brief Adds mass to the mass that the law gives to a point.
  distrib_description& inflated_at(double point) {
    atoms.push_back({atom_kind::inflated, point});
    return *this;
  }
  /// \brief Adds a point whose whole mass is separate from the law.
  distrib_description& adjusted_at(double point) {
    atoms.push_back({atom_kind::adjusted, point});
    return *this;
  }
  /// \brief The law of map(X), with X under this law; the numbers of the map are constants.
  /// \throw laplace::model::model_error If called twice.
  distrib_description& transformed(map_description map) {
    if (transformation)
      refuse(model_error_code::contradictory_statement, "transformed", "the law is transformed already");
    transformation = std::move(map);
    return *this;
  }
  /// \brief `count` components of this law, drawn row by row.
  /// \throw laplace::model::model_error If the law has components already or `count < 2`.
  distrib_description& mixture(int count) {
    return with_components("mixture", {.kind = component_kind::mixture, .count = count});
  }
  /// \brief `count` components of this law, drawn once per level of a grouping.
  /// \throw laplace::model::model_error If the law has components already or `count < 2`.
  distrib_description& latent_classes(int count, latent_classes_options options) {
    return with_components("latent_classes",
                           {.kind = component_kind::latent_classes, .count = count, .by = std::move(options.by)});
  }
  /// \brief `count` components of this law, which follow a Markov chain along an order.
  /// \throw laplace::model::model_error If the law has components already or `count < 2`.
  distrib_description& hidden_states(int count, hidden_states_options options) {
    return with_components("hidden_states", {.kind = component_kind::hidden_states,
                                             .count = count,
                                             .order = std::move(options.order),
                                             .series = std::move(options.series),
                                             .initial = options.initial});
  }

  bool operator==(const distrib_description&) const = default;

 private:
  [[noreturn]] void refuse(model_error_code code, const char* method, const char* why) const {
    throw model_error(code, {}, name + "." + method + "(): " + why);
  }
  distrib_description& with_components(const char* method, component_description c) {
    if (components) refuse(model_error_code::contradictory_statement, method, "the law has components already");
    if (c.count < 2) refuse(model_error_code::invalid_number, method, "at least 2 components are needed");
    components = std::move(c);
    return *this;
  }
};

// ---------------------------------------------------------------- laws

/// \ingroup model_laws
/// \brief A law by its name, for example `named_distrib("gamma1")`.
inline distrib_description named_distrib(std::string name) {
  distrib_description d;
  d.name = std::move(name);
  return d;
}
/// \ingroup model_laws
/// \brief The multivariate Gaussian; without a structure the choice is left to the library.
inline distrib_description mvgaussian_distrib() { return named_distrib("mvgaussian"); }
/// \ingroup model_laws
/// \brief The multivariate Gaussian with the given structure.
inline distrib_description mvgaussian_distrib(structure_description structure) {
  distrib_description d = mvgaussian_distrib();
  d.structure = std::move(structure);
  return d;
}
/// \ingroup model_laws
/// \brief The multivariate Student t; without a structure the choice is left to the library.
inline distrib_description mvstudent_distrib() { return named_distrib("mvstudent"); }
/// \ingroup model_laws
/// \brief The multivariate Student t with the given structure.
inline distrib_description mvstudent_distrib(structure_description structure) {
  distrib_description d = mvstudent_distrib();
  d.structure = std::move(structure);
  return d;
}
/// \ingroup model_laws
/// \brief The multivariate Gaussian whose matrix is the precision; without a structure the choice is left to the
/// library.
inline distrib_description mvgaussian2_distrib() { return named_distrib("mvgaussian2"); }
/// \ingroup model_laws
/// \brief The multivariate Gaussian whose matrix is the precision, with the given structure.
inline distrib_description mvgaussian2_distrib(structure_description structure) {
  distrib_description d = mvgaussian2_distrib();
  d.structure = std::move(structure);
  return d;
}
/// \ingroup model_laws
/// \brief The multivariate Student t whose matrix is the inverse of the scale matrix; without a structure the choice is
/// left to the library.
inline distrib_description mvstudent2_distrib() { return named_distrib("mvstudent2"); }
/// \ingroup model_laws
/// \brief The multivariate Student t whose matrix is the inverse of the scale matrix, with the given structure.
inline distrib_description mvstudent2_distrib(structure_description structure) {
  distrib_description d = mvstudent2_distrib();
  d.structure = std::move(structure);
  return d;
}
/// \ingroup model_laws
/// \brief The multivariate power exponential; without a structure the choice is left to the library.
inline distrib_description mvpowerexp_distrib() { return named_distrib("mvpowerexp"); }
/// \ingroup model_laws
/// \brief The multivariate power exponential with the given structure.
inline distrib_description mvpowerexp_distrib(structure_description structure) {
  distrib_description d = mvpowerexp_distrib();
  d.structure = std::move(structure);
  return d;
}
/// \ingroup model_laws
/// \brief The multivariate power exponential whose matrix is the inverse of the scale matrix; without a structure the
/// choice is left to the library.
inline distrib_description mvpowerexp2_distrib() { return named_distrib("mvpowerexp2"); }
/// \ingroup model_laws
/// \brief The multivariate power exponential whose matrix is the inverse of the scale matrix, with the given structure.
inline distrib_description mvpowerexp2_distrib(structure_description structure) {
  distrib_description d = mvpowerexp2_distrib();
  d.structure = std::move(structure);
  return d;
}
/// \ingroup model_laws
/// \brief Options of multinomial_distrib() and dirichlet_distrib().
struct shares_options {
  std::string reference{};  ///< the coordinate whose share the others are compared to; empty: the last
};
/// \ingroup model_laws
/// \brief The multinomial.
inline distrib_description multinomial_distrib(shares_options options = {}) {
  distrib_description d = named_distrib("multinomial");
  d.reference = std::move(options.reference);
  return d;
}
/// \ingroup model_laws
/// \brief The Dirichlet.
inline distrib_description dirichlet_distrib(shares_options options = {}) {
  distrib_description d = named_distrib("dirichlet");
  d.reference = std::move(options.reference);
  return d;
}
/// \ingroup model_laws
/// \brief The ordinal law.
inline distrib_description ordinal_distrib(ordinal_options options = {}) {
  distrib_description d = named_distrib("ordinal");
  d.ordinal = std::move(options);
  return d;
}
/// \ingroup model_laws
/// \brief A vector whose coordinates have the laws `margins`, joined by `coupling`: gaussian_coupling() or
/// student_coupling().
inline distrib_description copula_distrib(std::vector<distrib_description> margins, coupling_description coupling) {
  distrib_description d = named_distrib("copula");
  d.margins = std::move(margins);
  d.coupling = std::move(coupling);
  return d;
}
/// \ingroup model_laws
/// \brief A vector whose coordinates have the laws `margins`, joined by a Gaussian copula.
inline distrib_description copula_distrib(std::vector<distrib_description> margins, structure_description correlation) {
  return copula_distrib(std::move(margins), gaussian_coupling(std::move(correlation)));
}

/// \ingroup model_laws
/// \brief Options of ridge_law().
struct ridge_law_options {
  std::optional<hyper_setting> sigma;  ///< the standard deviation \f$\sigma\f$ of a coefficient
};
/// \ingroup model_laws
/// \brief Options of lasso_law().
struct lasso_law_options {
  std::optional<hyper_setting> lambda;  ///< the rate \f$\lambda\f$
};
/// \ingroup model_laws
/// \brief Options of elastic_net_law().
struct elastic_net_law_options {
  std::optional<hyper_setting> lambda{};  ///< the weight \f$\lambda\f$ of the whole penalty
  std::optional<hyper_setting> alpha{};   ///< the share \f$\alpha\f$ of the lasso part, between 0 and 1
};
/// \ingroup model_laws
/// \brief Options of scad_law().
struct scad_law_options {
  std::optional<hyper_setting> lambda{};  ///< the slope of the penalty at zero
  std::optional<hyper_setting> a{};       ///< how far from zero the penalty becomes constant
};
/// \ingroup model_laws
/// \brief Options of mcp_law().
struct mcp_law_options {
  std::optional<hyper_setting> lambda{};  ///< the slope of the penalty at zero
  std::optional<hyper_setting> gamma{};   ///< how far from zero the penalty becomes constant
};
/// \ingroup model_laws
/// \brief Options of group_lasso_law().
struct group_lasso_law_options {
  std::optional<hyper_setting> sigma;  ///< the scale \f$\sigma\f$ of \f$\lVert b \rVert / (2\sigma)\f$
};

namespace detail_description {
inline distrib_description ready_law(const char* name,
                                     std::vector<std::pair<const char*, std::optional<hyper_setting>>> settings) {
  distrib_description d = named_distrib(name);
  for (auto& s : settings)
    if (s.second) d.hyper(s.first, std::move(*s.second));
  return d;
}
}  // namespace detail_description

/// \ingroup model_laws
/// \brief Independent Gaussian coefficients with mean zero (`gaussian1`); parameter `sigma`.
inline distrib_description ridge_law(ridge_law_options options = {}) {
  return detail_description::ready_law("ridge", {{"sigma", options.sigma}});
}
/// \ingroup model_laws
/// \brief A constant density: coefficients without a penalty and without hyperparameters, for a block without a grouping.
inline distrib_description flat_law() { return named_distrib("flat"); }
/// \ingroup model_laws
/// \brief Independent coefficients with density proportional to \f$e^{-\lambda |b|}\f$ (`laplace2`); parameter
///        `lambda`.
inline distrib_description lasso_law(lasso_law_options options = {}) {
  return detail_description::ready_law("lasso", {{"lambda", options.lambda}});
}
/// \ingroup model_laws
/// \brief Independent coefficients whose penalty mixes a lasso and a ridge (`enet`); parameters `lambda` and `alpha`.
inline distrib_description elastic_net_law(elastic_net_law_options options = {}) {
  return detail_description::ready_law("elastic_net", {{"lambda", options.lambda}, {"alpha", options.alpha}});
}
/// \ingroup model_laws
/// \brief The smoothly clipped absolute deviation penalty (`scad`); parameters `lambda` and `a`.
inline distrib_description scad_law(scad_law_options options = {}) {
  return detail_description::ready_law("scad", {{"lambda", options.lambda}, {"a", options.a}});
}
/// \ingroup model_laws
/// \brief The minimax concave penalty (`mcp`); parameters `lambda` and `gamma`.
inline distrib_description mcp_law(mcp_law_options options = {}) {
  return detail_description::ready_law("mcp", {{"lambda", options.lambda}, {"gamma", options.gamma}});
}
/// \ingroup model_laws
/// \brief Groups of coefficients with density proportional to \f$e^{-\lVert b \rVert / (2\sigma)}\f$, \f$\lVert b
///        \rVert\f$ the Euclidean norm of the group (`mvpowerexp1` with \f$\Sigma = \sigma^2 I\f$ and
///        \f$\beta = 1/2\f$); parameter `sigma`, so a larger value penalizes less.
inline distrib_description group_lasso_law(group_lasso_law_options options = {}) {
  return detail_description::ready_law("group_lasso", {{"sigma", options.sigma}});
}
/// \ingroup model_laws
/// \brief A Gaussian law whose precision is proportional to a matrix of the data, given by name.
inline distrib_description quadratic_law(std::string matrix) {
  distrib_description d = named_distrib("quadratic");
  d.matrix = std::move(matrix);
  return d;
}

}  // namespace laplace::model
