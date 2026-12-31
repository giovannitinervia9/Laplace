#pragma once
// The penalized blocks of a lowered model: for every group of coefficients with a law, which law, over which coordinates,
// and where its hyperparameters are read. Then the penalty terms of the engine.

#include <laplace/engine/penalty_term.hpp>
#include <laplace/model/block_laws.hpp>
#include <laplace/model/block_penalties.hpp>
#include <laplace/model/plain_lowering.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace laplace::model {

/// \ingroup model_penalties
/// \brief What the coefficients of a penalized block belong to in the description.
enum class block_owner_kind {
  term,         ///< a term of an equation
  block,        ///< a block declared with `effects()` or `coefficients()`
  joined_terms  ///< penalized terms that carry the same name
};

/// \ingroup model_penalties
/// \brief A column of the equation of a hyperparameter.
struct equation_column {
  int coordinate = -1;          ///< its coefficient in lowered_penalties::coordinates; -1: an offset or a held coefficient
  double value = 1.0;           ///< the coefficient, when `coordinate` is -1
  std::vector<double> weights;  ///< the numbers that multiply it, one per copy of penalized_block::replicates
  /// the term of the equation and the label of the coefficient in it; `v: x` for the coefficient `x` of the declared
  /// value `v`; both empty for an offset
  std::string term, label;
  bool operator==(const equation_column&) const = default;
};

/// \ingroup model_penalties
/// \brief Where a hyperparameter of a penalized block is read. No member is set while it has candidates.
struct hyperparameter_source {
  int coordinate = -1;          ///< estimated: its number in lowered_penalties::coordinates; -1 otherwise
  std::optional<double> value;  ///< held: its natural value. With candidates, whoever chooses one writes it here
  /// With an equation: `default_link` of the hyperparameter of each copy is the sum of the columns times their coefficients.
  std::vector<equation_column> equation{};
  bool operator==(const hyperparameter_source&) const = default;
};

/// \ingroup model_penalties
/// \brief Coefficients that have a law: the law, the coordinates of each copy, and the hyperparameters.
struct penalized_block {
  block_owner_kind owner = block_owner_kind::term;  ///< what `term` names
  std::string equation;                      ///< as in lowered_term; empty for a block and for joined terms
  std::string term;                          ///< the identifier of the term, the name of the block, or the joined name
  std::string part;                          ///< which part of the owner, such as the level of a curve; empty: all of it
  block_law_table table;                     ///< the law
  std::vector<std::vector<int>> replicates;  ///< the coordinates of each copy, in the order of `table.coordinates`
  std::vector<std::string> replicate_labels;  ///< the name of each copy, such as the label of its level; may be empty
  std::vector<block_matrix> matrices;         ///< the matrices that the law reads
  std::vector<hyperparameter_source> sources;  ///< one per hyperparameter of `table`
  /// for each hyperparameter with an equation, in the order of `sources`, the model whose predictor is its equation,
  /// without its rows: what the equation at other rows reads
  std::vector<lowered_model> equation_models;
};

/// \ingroup model_penalties
/// \brief An estimated hyperparameter, or a coefficient of its equation, once however many blocks read it.
struct penalty_coordinate {
  std::string name;          ///< the name that it is shared by, or the one that its law gives it; `sd: x` for a coefficient
  int block = 0;             ///< the first block that reads it: its table gives the scale, the domain and the start
  int hyperparameter = 0;    ///< its number in that table
  bool coefficient = false;  ///< a coefficient of an equation, which has neither a natural scale nor a domain
  bool operator==(const penalty_coordinate&) const = default;
};

/// \ingroup model_penalties
/// \brief The penalized blocks of a model.
struct lowered_penalties {
  std::vector<penalized_block> blocks;          ///< in the order of lowered_model::terms
  std::vector<penalty_coordinate> coordinates;  ///< what the criterion has of the penalties, in the order met
  /// Coefficients that the fit must keep fixed besides lowered_model::held, because their law and the data leave them free.
  std::vector<held_coordinate> held;
  std::vector<lowering_decision> decisions;  ///< what was chosen
};

/// \ingroup model_penalties
/// \brief Finds the penalized blocks of a lowered model: smooths, effects of groupings, blocks and penalized terms.
///
/// A program that calls it links `Laplace::lowering` and `Laplace::catalogue`.
/// \param model The description given to lower_plain_model().
/// \param data Its data.
/// \param lowered What lower_plain_model() returned for them.
/// \throw laplace::model::model_error If a law has no compiled penalty, if a setting is not one that its law can have, or
///   if the law of effects that depend on each other leaves free something that other coefficients of the model already
///   give.
lowered_penalties lower_penalties(const model_description& model, const data_table& data, const lowered_model& lowered);

/// \ingroup model_penalties
/// \brief The penalty terms of the engine. They own what they read.
/// \param penalties The blocks.
/// \param first_outer The outer coordinate of the first of `penalties.coordinates`; the others follow it.
/// \throw laplace::model::model_error If a hyperparameter with candidates has no value, a value is outside its domain, or
///   a matrix is not symmetric and positive semidefinite.
std::vector<engine::penalty_term> make_lowered_penalty_terms(const lowered_penalties& penalties, int first_outer);

/// \ingroup model_penalties
/// \brief The maps of `penalties.coordinates`, as the marginal criterion takes them: that of engine_hyperparameter() for a
/// hyperparameter, the identity for a coefficient of an equation.
std::vector<engine::penalty_hyperparameter> lowered_outer_hyperparameters(const lowered_penalties& penalties);

/// \ingroup model_penalties
/// \brief What the marginal criterion takes to integrate the effects of a grouping by points.
struct lowered_point_integral {
  std::vector<engine::penalty_term> terms;                      ///< the law of the effects as that of their normal scores
  std::vector<engine::penalty_hyperparameter> hyperparameters;  ///< as lowered_outer_hyperparameters(), for `terms`
  engine::quadrature_effects effects;                           ///< the laws that quadrature_criterion::integrate_by_points() takes
};

/// \ingroup model_penalties
/// \brief The same penalties for the integral by points; the outer vector is the same.
/// \throw laplace::model::model_error If the blocks are not one or two effects of one grouping that the points integrate.
lowered_point_integral lower_point_integral(const lowered_penalties& penalties);

/// \ingroup model_penalties
/// \brief The least degrees of freedom that a fit by points estimates for a Student t copula of effects.
///
/// Near 1 the density of the scores has long arms along the diagonals, and with few rows a sum over few points can be too large
/// there, so that the search goes there.
inline constexpr double least_coupling_nu_with_points = 2.0;

/// \ingroup model_penalties
/// \brief Gives the estimated degrees of freedom of a Student t copula the lower end `least_coupling_nu_with_points`.
void bound_coupling_for_points(lowered_penalties& penalties);

}  // namespace laplace::model
