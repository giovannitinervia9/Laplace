#pragma once
// From a description by names and its data to the model that the engine fits (laplace::engine::row_model_spec), for
// models whose parameters are sums of terms that are linear in their coefficients, of formulas, of named curves and of
// smooths of a value of the model.

#include <laplace/basis/bspline.hpp>
#include <laplace/engine/row_model.hpp>
#include <laplace/model/data_table.hpp>
#include <laplace/model/description.hpp>
#include <laplace/model/lowering_decision.hpp>

#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace laplace::model {

/// \ingroup model_lowering
/// \brief A coordinate of the engine's model in the words of the description.
struct lowered_coordinate {
  std::string equation;  ///< the parameter, the declared value or the part of a recursion whose equation has it, `mu.Asym` for the
                         ///< equation of the parameter `Asym` of a formula in that of `mu`, `mu[2]` for the equation of one
                         ///< component; empty for a block
  std::string term;      ///< the identifier of its term, unique in the equation; the name of the block for a block
  std::string label;     ///< its name in the term, such as `x1`, `treatment[b]`, `basis[3]` or `plate[a]`
  std::vector<int> parameters{};  ///< the parameters of the law that it feeds, by index in lowered_model::parameters
  bool negated = false;  ///< it is minus the coefficient of the description, as for a constant move between hidden states
  bool operator==(const lowered_coordinate&) const = default;
};

/// \ingroup model_lowering
/// \brief The coordinates of one term, or of one block.
///
/// Without a grouping, they are `first` to `first + count - 1`. With one, `first` is the place of the first of them
/// among those of a level, and `count` how many a level has: that of level `g` and place `j` is
/// `groupings[grouping].first_coordinate + g * groupings[grouping].width + first + j`.
///
/// A coefficient that another term shares (model_term::shared_coefficients) is a coordinate of the first term that has it.
/// It is not among the `count` of the others, and `coordinates` has where it is.
struct lowered_term {
  std::string equation;  ///< as in lowered_coordinate
  std::string term;      ///< as in lowered_coordinate
  int first = 0;         ///< the first coordinate, or place in a level
  int count = 0;         ///< the number of coordinates, or of coordinates per level
  int grouping = -1;     ///< the index in lowered_model::groupings; -1: none
  std::optional<model_term> source{};  ///< the term of the description, with its law, options and roles; none for a block
  std::vector<int> coordinates{};      ///< of every coefficient, in the order of the term; empty if none is shared
  bool operator==(const lowered_term&) const = default;
};

/// \ingroup model_lowering
/// \brief A coordinate that the description holds at a value.
struct held_coordinate {
  int coordinate = 0;  ///< the coordinate
  double value = 0.0;  ///< its value
  bool operator==(const held_coordinate&) const = default;
};

/// \ingroup model_lowering
/// \brief A parameter of the law of the response, or the exponent of its Box-Cox or Yeo-Johnson transform. The value that feeds a
///        parameter of the law is in `spec.param_value`.
struct lowered_parameter {
  std::string name;            ///< its name
  map_description link;        ///< its link, or the map of the law's own free scale, which takes no node
  std::optional<double> held;  ///< the value at which the law holds it, on its natural scale
  int component = 0;           ///< the component or hidden state, counted from one, for a move the state left; 0: none
  int to = 0;                  ///< for a move, the state reached, counted from one; 0 otherwise
  bool free_scale = false;     ///< whether the law reads the value of the equation itself, before the inverse of `link`
  bool operator==(const lowered_parameter&) const = default;
};

/// \ingroup model_lowering
/// \brief A grouping of the engine's model.
struct lowered_grouping {
  std::string factor;               ///< the factor whose levels have coordinates, or latent classes
  std::string column;               ///< the column that gives the level of a row, the factor itself unless `at()` names another
  std::vector<std::string> levels;  ///< the labels of the levels, those without rows included
  int first_coordinate = 0;         ///< the coordinate of the first place of the first level
  int width = 0;                    ///< the coordinates of a level; 0 for latent classes without effects of the factor
  int read_from = -1;               ///< the grouping whose coordinates it reads; -1: it has its own
  bool operator==(const lowered_grouping&) const = default;
};

/// \ingroup model_lowering
/// \brief One direction of a smooth, with everything that was chosen: it rebuilds the basis at new values.
struct lowered_margin {
  std::string column;                          ///< the explanatory variable; empty for a smooth of a value
  smooth_basis basis = smooth_basis::bspline;  ///< the basis
  int dimension = 0;                           ///< the number of basis functions
  int degree = 0;                              ///< the degree of the pieces, or of the polynomials; 0 for Fourier
  double lower = 0.0;                          ///< the lower end of the interval; a period starts there
  double upper = 0.0;                          ///< the upper end; for a periodic basis, `lower` plus the period
  smooth_penalty penalty;                      ///< the penalty
  bool operator==(const lowered_margin&) const = default;
};

/// \ingroup model_lowering
/// \brief Another term that reads a shared curve.
struct lowered_smooth_place {
  std::string equation;  ///< as in lowered_coordinate
  std::string term;      ///< as in lowered_coordinate
  std::string column;    ///< the column that the curve is read at
  bool operator==(const lowered_smooth_place&) const = default;
};

/// \ingroup model_lowering
/// \brief A smooth: its basis, its constraint and the matrices of its penalty.
///
/// The curve `c` of `curves`, counted from zero, has the coordinates `first + c * columns` to
/// `first + (c + 1) * columns - 1`, and its penalty is a sum over `penalty` of a positive factor times
/// \f$\beta^\top S \beta\f$. Matrices are column-major. When `free_columns` is not negative, the first `free_columns` rows and columns
/// of every matrix are zero, and the other functions are orthogonal to the first ones over the rows of the curve.
struct lowered_smooth {
  std::string equation;                      ///< as in lowered_coordinate
  std::string term;                          ///< as in lowered_coordinate
  std::vector<lowered_margin> margins;       ///< the directions; in a product of bases the last one varies fastest
  std::string by;                            ///< the factor or the number that multiplies; empty: none
  std::vector<std::string> levels;           ///< by a factor: the level of each curve
  int first = 0;                             ///< the first coordinate
  int columns = 0;                           ///< the coefficients of a curve
  int curves = 1;                            ///< the number of curves
  int free_columns = -1;                     ///< the first coefficients of a curve, those that no penalty reaches, on the criterion; -1: not apart
  int dropped_column = -1;                   ///< the basis function left out, counted from zero; -1: none
  /// \f$T\f$, functions by `columns`: the rows are \f$b(x)^\top T\f$; empty: none. With `free_columns` positive and several curves,
  /// one for each curve, in their order.
  std::vector<double> transform;
  /// One matrix `columns` by `columns` per direction, or their sum when they have one smoothing parameter.
  std::vector<std::vector<double>> penalty;
  /// With smooth_options::shared_curve, the other terms that read the curve. It has mean zero over the values of all the columns
  /// together, if it has no constant.
  std::vector<lowered_smooth_place> also_at;
  bool operator==(const lowered_smooth&) const = default;
};

/// \ingroup model_lowering
/// \brief Smooths of a model, each by its equation and its term as in lowered_coordinate.
using smooth_places = std::set<std::pair<std::string, std::string>>;

/// \ingroup model_lowering
/// \brief A factor of a `linear_term()` and the levels that have coefficients.
struct lowered_factor {
  std::string equation;                             ///< as in lowered_coordinate
  std::string term;                                 ///< as in lowered_coordinate
  std::string column;                               ///< the factor
  std::vector<std::string> levels;                  ///< the labels of the levels with rows, in their order
  factor_coding coding = factor_coding::treatment;  ///< the coding, which says which of `levels` is the reference
  bool operator==(const lowered_factor&) const = default;
};

/// \ingroup model_lowering
/// \brief A column that new rows must have.
struct lowered_column {
  std::string name;                         ///< its name
  column_kind kind = column_kind::numeric;  ///< its kind
  std::int64_t width = 1;                   ///< the number of its columns, for a matrix
  std::vector<std::string> column_names{};  ///< the names of its columns, for a matrix that has them
  bool operator==(const lowered_column&) const = default;
};

/// \ingroup model_lowering
/// \brief A parameter of a formula or of a curve.
struct lowered_nonlinear_parameter {
  std::string name;             ///< its name in the formula or in the curve
  map_description link;         ///< its link
  int value = -1;               ///< the value of its equation, before the link: a linear predictor or a node of the engine's model
  std::optional<double> start;  ///< the starting value that the description gives, on the natural scale
  bool operator==(const lowered_nonlinear_parameter&) const = default;
};

/// \ingroup model_lowering
/// \brief A formula or a named curve, which has no coordinates of its own.
struct lowered_nonlinear_term {
  std::string equation;  ///< as in lowered_coordinate
  std::string term;      ///< as in lowered_coordinate
  int value = -1;        ///< its value in the engine's model
  std::vector<lowered_nonlinear_parameter> parameters;  ///< all its parameters, those of a curve in the curve's order
  bool operator==(const lowered_nonlinear_term&) const = default;
};

/// \ingroup model_lowering
/// \brief A coefficient of a recursion: it multiplies a past score or a past level.
struct lowered_recursion_coefficient {
  std::string name;       ///< its name, such as `kappa[1]` for a score and `xi[1]` for a level
  std::string equation;   ///< the equation that its coordinates have in lowered_coordinate, such as `mu.kappa[1]`
  int parameter = 0;      ///< the parameter whose level it moves, by index in lowered_model::parameters
  int source = 0;         ///< the parameter whose score or level it multiplies
  bool of_level = false;  ///< whether it multiplies a level rather than a score
  int lag = 1;            ///< how many rows before
  int coordinate = -1;    ///< its coordinate, when it is one; -1: it has a predictor
  /// its linear predictor, when it has an equation or shares the scale of one that has; -1: it has a coordinate
  int predictor = -1;
  bool operator==(const lowered_recursion_coefficient&) const = default;
};

/// \ingroup model_lowering
/// \brief A level of a recursion.
struct lowered_recursion_level {
  int parameter = 0;        ///< the parameter whose equation has it, by index in lowered_model::parameters
  int constant = -1;        ///< the coordinate of the constant that is added at each step; -1: the step has none
  bool stationary = false;  ///< whether the coefficients of its own past are on a scale that keeps it stationary
  bool operator==(const lowered_recursion_level&) const = default;
};

/// \ingroup model_lowering
/// \brief What the coordinates of a recursion driven by scores are.
struct lowered_recursion {
  std::vector<lowered_recursion_level> levels;              ///< the levels, in the order of the law's parameters
  std::vector<lowered_recursion_coefficient> coefficients;  ///< the coefficients, each level's own ones first
  bool operator==(const lowered_recursion&) const = default;
};

/// \ingroup model_lowering
/// \brief A coefficient shared by the subjects in the equation of a change or of a position: it adds itself times `value` to
///        the effect of each subject.
struct lowered_break_point_constant {
  int effect = 0;             ///< the change or position, as in lowered_break_point::group_effect
  int coordinate = 0;         ///< the coordinate of the coefficient, which no row of the design reads
  std::vector<double> value;  ///< one number for each subject, from lower_new_rows() for each row; empty: 1 for all, the level of the effect
  bool operator==(const lowered_break_point_constant&) const = default;
};

/// \ingroup model_lowering
/// \brief Where the design of the engine has the change at a break-point common to all the rows, by index in
///        `row_model_spec::design`.
struct lowered_break_point_change {
  std::vector<int> slope_entries;  ///< the columns of the equation of a change of slope
  std::vector<int> jump_entries;   ///< the columns of the equation of a jump
  int working_entry = -1;          ///< the column of the place
  bool operator==(const lowered_break_point_change&) const = default;
};

/// \ingroup model_lowering
/// \brief A break-point term.
///
/// Its effects are, for each break-point in turn, the change of slope or of level (both, the slope first, for the kind
/// `slope_and_jump`) and then the position. The coordinates of their equations have the equations `mu.change[1]`,
/// `mu.jump[1]` and `mu.position[1]` in lowered_coordinate.
///
/// When no position has an effect of a grouping the places are common to all the rows, and the design has the columns of the
/// changes. In lower_plain_model() and lower_new_rows() they hold the values of the equation alone: the fit multiplies those of a
/// slope by \f$(z - \psi)_+\f$ and those of a jump by \f$\mathbf{1}(z > \psi)\f$, with \f$\psi\f$ the place. The coordinate of the
/// position of a slope is then the last step of its place, zero at the end of a fit, and has the variance of the place. That of a
/// jump is zero in every fit.
struct lowered_break_point {
  std::string equation;           ///< as in lowered_coordinate
  std::string term;               ///< as in lowered_coordinate
  std::string column;             ///< the column along which the changes happen
  int predictor = 0;              ///< the linear predictor that the term enters
  break_point_change kind = break_point_change::slope;  ///< what changes
  int count = 1;                  ///< the number of break-points
  std::vector<double> z;          ///< the value of `column` in each row
  std::vector<int> group_effect;  ///< for each effect, the place among the coordinates of a subject that it adds; -1: none
  std::vector<lowered_break_point_constant> constants;  ///< the coefficients shared by the subjects, by effect
  bool common = false;            ///< the places are common to all the rows; the members below are then set
  bool same_equation = false;     ///< its changes have the same equation
  std::vector<lowered_break_point_change> changes;  ///< by break-point
  std::vector<double> places;     ///< of the fit, increasing; from lower_plain_model() empty
  std::vector<double> shares;     ///< for a slope whose place is a value of `column`: the share of its working column there
  bool operator==(const lowered_break_point&) const = default;
};

/// \ingroup model_lowering
/// \brief The columns of a penalized term from which a linear predictor has the means subtracted.
struct lowered_centered_columns {
  int term = 0;                  ///< the term, by index in lowered_model::terms
  int predictor = 0;             ///< the linear predictor
  std::vector<int> coordinates;  ///< the coefficients of the columns, in increasing order
  std::vector<double> mean;      ///< the mean of the column of each, over the rows of the fit
  bool operator==(const lowered_centered_columns&) const = default;
};

/// \ingroup model_lowering
/// \brief The engine's model of a description, and what its coordinates are.
///
/// `spec.distrib` and `spec.distrib_instance` keep their defaults: the compiled form of the law is chosen elsewhere, from
/// `law` and `windowed`. A multinomial law is made with `size = 0`: `validate()` has compared the counts of each row with `size`.
/// The shares of a law are in `spec.y` in the order of the user, but for the reference, which is the last.
struct lowered_model {
  engine::row_model_spec spec;                  ///< the model of the engine
  std::vector<std::int64_t> rows;               ///< the rows of the table that its rows are, from zero
  distrib_description law;                      ///< the law to compile: as described, without the constant bounds if the rows have them
  /// The last three data of the law are `entry`, `exit` and `upper`, for each row; of a copula, the last data are the upper
  /// ends of its responses, and `spec.y` has the lower ones.
  bool windowed = false;
  std::vector<std::string> response_coordinates;  ///< the names of the coordinates of a vector response, in the order of the user; empty for one number
  std::vector<lowered_parameter> parameters;    ///< the parameters of the law, in the law's order, then `exponent` if any
  std::vector<lowered_coordinate> coordinates;  ///< one per coordinate, in the engine's order
  std::vector<lowered_term> terms;              ///< the terms and blocks that have coordinates, in the order met
  std::vector<lowered_grouping> groupings;      ///< the groupings, in the engine's order
  std::vector<lowered_smooth> smooths;          ///< the smooths, in the order met
  std::vector<lowered_factor> factors;          ///< the factors of linear terms, in the order met
  std::vector<lowered_column> columns;          ///< the columns read, but for the response, its limits and the weights
  std::vector<lowered_nonlinear_term> nonlinear_terms;  ///< the formulas and the curves, in the order of their nodes
  /// the knots that `spec.smooths` points at, shared by the copies of the model: keep one as long as `spec`
  std::vector<std::shared_ptr<const basis::bspline_basis_owner>> value_bases;
  std::optional<lowered_recursion> recursion;   ///< the recursion driven by scores, if the model has one
  std::vector<lowered_break_point> break_points;  ///< the break-point terms, which `spec` does not have
  std::vector<held_coordinate> held;            ///< the coordinates to keep fixed in the fit, in increasing order
  std::vector<lowered_centered_columns> centered;  ///< the penalized columns without their means
  std::vector<lowering_decision> decisions;     ///< what was chosen
};

/// \ingroup model_lowering
/// \brief Builds the engine's model of a description whose parameters are sums of terms linear in their coefficients, of
///   formulas, of named curves, of smooths of a value and of values of other parameters, with at most one recursion
///   driven by scores, or with break-point terms. The law of one number may have components: a mixture, latent classes or hidden states.
///
/// The same arguments give the same result. It launches no kernel, but Kokkos must be initialized: the knots of a
/// B-spline are stored in Views.
/// \param model A description that validate() accepts for `data`; what validate() checks is not checked again.
/// \param data Its data.
/// \param rows The rows to use, as validate() returns them.
/// \throw laplace::model::model_error For a part of the model that is none of these (code `unsupported_combination`),
///   for what the rows cannot identify, for a basis that cannot be built, for a formula that does not compile, and for
///   more parameters, predictors, nodes or groupings than the engine holds.
lowered_model lower_plain_model(const model_description& model, const data_table& data,
                                const std::vector<std::int64_t>& rows);

/// \ingroup model_lowering
/// \brief What lower_new_rows() does with a level of a grouping that the fit does not have.
enum class new_level_rule {
  refuse,  ///< An error that names the level.
  at_zero  ///< Its effects are zero, the centre of their law.
};

/// \ingroup model_lowering
/// \brief Builds the engine's model of new rows in the coordinates of a model already lowered.
///
/// Nothing is chosen again from the new rows: the bases and their constraints, the levels, the references and the order of
/// the groupings are those of `fitted`, and levels are matched by label. Of the data only `fitted.columns` are read, so the
/// new rows need no response. In its place every row has that of the first row of `fitted`, or the interval of the whole line
/// if `fitted.windowed`; a window then has only the constant bounds of the law. The rows have no weights. Everything in the
/// result other than `spec` and `rows` equals `fitted`, except that `value_bases` are the result's own. With break-points of
/// each subject `spec.group` is -1 for a new level.
/// \param model The description that `fitted` was built from.
/// \param fitted What lower_plain_model() returned for the data of the fit. Of its `spec` only the response of the first
///   row and `response_dimension` are read.
/// \param data The new data.
/// \param rows The rows of `data` to use, counted from zero, complete in `fitted.columns` (data_table::complete_rows()).
/// \param new_levels What to do with a level of a grouping that is not in `fitted`.
/// \throw laplace::model::model_error For a column that is missing, of another kind or width, or without a finite value in
///   one of the rows; for a level that has no coefficients (code `unknown_label`); for a model with a recursion or with
///   hidden states (code `unsupported_combination`).
/// \throw std::invalid_argument If `fitted` is not the lowering of `model`.
lowered_model lower_new_rows(const model_description& model, const lowered_model& fitted, const data_table& data,
                             const std::vector<std::int64_t>& rows, new_level_rule new_levels = new_level_rule::refuse);

/// \ingroup model_lowering
/// \brief Writes a response observed exactly in the form of a censored one, for a law that is compiled only in that form.
///
/// The likelihood does not change. Each row gets an infinite window, narrowed to the constant bounds of the law, which
/// leave `law` unless it has points of mass. With a copula each value is an interval with equal ends.
/// \param model A lowered model whose response is one number, or that of a copula, without a window and without a Box-Cox or
///   Yeo-Johnson transform.
/// \throw std::invalid_argument For another response.
void window_exact_response(lowered_model& model);

}  // namespace laplace::model
