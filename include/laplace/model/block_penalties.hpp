// The compiled side of the law of a block: from the table made by describe_block_law() to the penalty terms of the
// engine, the numbers of its hyperparameters on their three scales, their starts, and the covariance that they give.
//
// Host code in the CMake target Laplace::block_laws, which compiles every penalty type of the closed list; this header
// names no penalty type.
#pragma once

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <laplace/bijector/scalar.hpp>
#include <laplace/engine/effect_scores.hpp>
#include <laplace/engine/penalty_term.hpp>
#include <laplace/model/block_laws.hpp>

namespace laplace::model {

/// \ingroup model_block_laws
/// \brief The bijector that a description names.
/// \throw laplace::model::model_error If there is no map with the name, or it is not given as many numbers as it takes.
bijector::scalar_bijector scalar_bijector_of(const map_description& map);

/// \ingroup model_block_laws
/// \brief The map of the free coordinate of a hyperparameter, as the engine takes it.
engine::penalty_hyperparameter engine_hyperparameter(const block_hyperparameter& h);

/// \ingroup model_block_laws
/// \brief The free coordinate of a natural value: `default_link` of it.
double hyperparameter_free_value(const block_hyperparameter& h, double natural);
/// \ingroup model_block_laws
/// \brief The natural value of a free coordinate.
double hyperparameter_natural_value(const block_hyperparameter& h, double free);
/// \ingroup model_block_laws
/// \brief The derivative of the natural value in the free coordinate, which takes a standard error from one to the other.
double hyperparameter_natural_derivative(const block_hyperparameter& h, double free);
/// \ingroup model_block_laws
/// \brief The number that the engine keeps for a natural value.
double hyperparameter_engine_value(const block_hyperparameter& h, double natural);

/// \ingroup model_block_laws
/// \brief A square matrix of the data, by rows.
struct block_matrix {
  int size = 0;                 ///< the number of rows
  std::vector<double> entries;  ///< `size * size` numbers, by rows
  /// A factor \f$R\f$ with \f$R^\top R\f$ equal to the matrix, by rows of `size` numbers. Empty: it comes from the eigenvectors.
  std::vector<double> factor{};
};

/// \ingroup model_block_laws
/// \brief The penalty terms of a block: one for the law of the whole block or for joined laws, or one per coordinate.
/// \param table The law of the block, from describe_block_law().
/// \param replicates The coefficients of each copy of the block, one per coordinate, as coordinates of the model.
/// \param outer Per hyperparameter, the outer coordinate that it reads, or -1 where it is held.
/// \param natural Per hyperparameter, its natural value; read only where `outer` is -1.
/// \param matrices The matrices that the law reads, as many as `table.matrices`.
/// \param on_scores Only with joined laws: the density of the normal scores, without the change of variable to the coefficients.
/// \return The terms, in the order of `table.laws`. They own what they read, and so do the copies of their
/// penalties made by `clone()`: neither the arguments nor the terms have to outlive them.
/// \throw laplace::model::model_error If a count is wrong, a held value is outside its domain, or a matrix is not
/// symmetric and positive semidefinite.
std::vector<engine::penalty_term> make_block_penalty_terms(const block_law_table& table,
                                                           const std::vector<std::vector<int>>& replicates,
                                                           const std::vector<int>& outer,
                                                           const std::vector<double>& natural,
                                                           const std::vector<block_matrix>& matrices = {}, bool on_scores = false);

/// \ingroup model_block_laws
/// \brief The laws of one or two effects as laws joined by their normal scores.
struct score_form {
  block_law_table table;  ///< one law of one number for each effect, joined; make_block_penalty_terms() takes it with `on_scores`
  /// For each hyperparameter of `table`, the table and the row it comes from; -1, -1 for a correlation to be held at 0. A
  /// hyperparameter common to the two effects is there twice.
  std::vector<std::pair<int, int>> rows;
};

/// \ingroup model_block_laws
/// \brief The laws of the effects of a level as a law of their normal scores: one block of one or two effects, or two of one.
///
/// Separate effects are joined with a correlation of 0. The number that the engine keeps becomes the natural value of each
/// hyperparameter of a law.
/// \throw std::logic_error If why_no_points() of a table is not empty, or if the effects are more than two.
score_form score_form_of(const std::vector<block_law_table>& tables);

/// \ingroup model_block_laws
/// \brief The quantile and the normal score of a law of one coefficient, by its name in `laplace/distrib/`.
/// \throw laplace::model::model_error If the law has none.
std::shared_ptr<const engine::effect_score> effect_score_of_law(const std::string& law);

namespace detail_block {
// For each term of make_block_penalty_terms() and each of its hyperparameters, the place in `table.hyperparameters`; -1 for
// a number that the table does not count: a constant of the law, or the location of a joined law.
std::vector<std::vector<int>> places_in_terms(const block_law_table& table);
}  // namespace detail_block

/// \ingroup model_block_laws
/// \brief The free coordinates from which the hyperparameters start.
///
/// A held value is itself, and candidates give the first of them; those of a grid from the data are not known yet, and
/// give 1. An estimated one starts so that the coefficients have
/// the standard deviations `sd`, no correlation, and the shape that its law starts from. A scale that several coordinates
/// share starts from the root mean square of theirs, each times its weight; that of a law of differences reads `sd` as
/// the standard deviations of the differences. A weight of a matrix starts at its trace ratio.
/// \param table The law of the block.
/// \param sd The standard deviation of each coordinate, positive.
/// \param trace_ratios One positive number per matrix of a `quadratic` law: the trace of the information of the
/// coefficients over that of the matrix. Read only when such a weight is estimated.
/// \return One free coordinate per hyperparameter.
/// \throw laplace::model::model_error If a length is wrong, a number is not positive, or a trace ratio is needed and not
/// given.
std::vector<double> block_start_values(const block_law_table& table, const std::vector<double>& sd,
                                       const std::vector<double>& trace_ratios = {});

/// \ingroup model_block_laws
/// \brief The candidate values of the strength of a law whose setting is a grid from the data, strongest first.
///
/// The first value is the weakest penalty at which every coefficient of the block is zero, given the gradient of the
/// log-likelihood there. With \f$g_{jc}\f$ the derivative in coefficient \f$j\f$ of copy \f$c\f$ and \f$w_j\f$ its weight, it is
/// \f$\lambda = \max_{j,c}\lvert g_{jc}\rvert / w_j\f$ for `lasso`, `laplace2`, `scad` and `mcp`, that number over
/// \f$\alpha\f$ for `elastic_net` and `enet`, \f$\sigma = 1/\lambda\f$ for `laplace1`, and
/// \f$\sigma = 1/(2\max_c \lVert g_c\rVert)\f$ for `group_lasso`. For `scad` and `mcp` zero is then a local minimum.
/// \param table The law of the block, with one setting made by grid_from_data().
/// \param gradients The derivatives of the log-likelihood in the coefficients of each copy of the block, one per
/// coordinate, where the block is zero and everything else is fitted.
/// \param natural One natural value per hyperparameter; only that of `alpha` is read.
/// \return As many values as the grid has, on the natural scale.
/// \throw laplace::model::model_error If no setting is a grid from the data, a length is wrong, a derivative is not
/// finite, or all of them are zero.
std::vector<double> block_data_grid(const block_law_table& table, const std::vector<std::vector<double>>& gradients,
                                    const std::vector<double>& natural);

/// \ingroup model_block_laws
/// \brief The standard deviations and the correlations of the coordinates of a block.
struct block_covariance {
  std::vector<double> sd;           ///< one standard deviation per coordinate
  std::vector<double> correlation;  ///< the correlation matrix, by rows
};

/// \ingroup model_block_laws
/// \brief The standard deviations and correlations that the law gives to the coordinates.
/// \param table The law of the block, of the form block_law_form::elliptical.
/// \param free One free coordinate per hyperparameter.
/// \throw laplace::model::model_error If the law has another form or the number of coordinates is wrong.
block_covariance covariance_of_block(const block_law_table& table, const std::vector<double>& free);

/// \ingroup model_block_laws
/// \brief The correlation matrix of the normal scores of the coordinates, by rows; the identity when the laws are not joined.
/// \param table The law of the block, with one law per coordinate.
/// \param free One free coordinate per hyperparameter.
/// \throw laplace::model::model_error If the number of coordinates is wrong.
std::vector<double> score_correlation_of_block(const block_law_table& table, const std::vector<double>& free);

/// \ingroup model_block_laws
/// \brief The derivative in the free coordinate k, counted from zero, of the correlations that covariance_of_block()
/// gives: the matrix by rows, with a zero diagonal.
/// \param table The law of the block, of the form block_law_form::elliptical.
/// \param free One free coordinate per hyperparameter.
/// \param k The free coordinate, counted from zero.
/// \throw laplace::model::model_error If the law has another form or the number of coordinates is wrong.
/// \throw std::out_of_range If there is no coordinate `k`.
std::vector<double> correlation_d1_of_block(const block_law_table& table, const std::vector<double>& free, int k);

/// \ingroup model_block_laws
/// \brief The derivative in the free coordinate k, counted from zero, of the standard deviations that
/// covariance_of_block() gives: one number per coordinate.
/// \param table The law of the block, of the form block_law_form::elliptical.
/// \param free One free coordinate per hyperparameter.
/// \param k The free coordinate, counted from zero.
/// \throw laplace::model::model_error If the law has another form or the number of coordinates is wrong.
/// \throw std::out_of_range If there is no coordinate `k`.
std::vector<double> standard_deviation_d1_of_block(const block_law_table& table, const std::vector<double>& free, int k);

/// \ingroup model_block_laws
/// \brief The free coordinates that give a covariance, or the closest to it that the structure can give.
///
/// The parameters of the matrix are read by the `params_from_matrix()` of its structure, whose correlations stay within
/// 0.99 of zero and which raises a variance or an eigenvalue below 1e-6 of the largest; a shape keeps the value that it has in `free`.
/// \param table The law of the block, of the form block_law_form::elliptical.
/// \param covariance The standard deviations, positive, and a positive definite correlation matrix.
/// \param[in,out] free One free coordinate per hyperparameter.
/// \throw laplace::model::model_error If the law has another form, a length is wrong, the matrix is not positive
/// definite, or it is a Student t with `nu` of 2 or less, which has no finite standard deviations.
void set_block_covariance(const block_law_table& table, const block_covariance& covariance, std::vector<double>& free);

/// \ingroup model_block_laws
/// \brief Whether effect_quantile() knows a law of an effect.
/// \param law A name of block_law_entry::law.
/// \return True when effect_quantile() accepts `law`.
bool has_effect_quantile(const std::string& law);

/// \ingroup model_block_laws
/// \brief The value \f$F^{-1}(\Phi(z))\f$ of an effect with the law \f$F\f$ whose normal score is \f$z\f$.
/// \param law A name of block_law_entry::law.
/// \param location The location of the law.
/// \param natural Its parameters after the location, on their natural scale, in the order of its hyperparameters.
/// \param score The normal score \f$z\f$.
/// \return The quantile \f$F^{-1}(\Phi(z))\f$.
/// \throw laplace::model::model_error With code not_applicable if has_effect_quantile() does not know `law`, or
/// length_mismatch if `natural` does not have the number of parameters that `law` takes.
double effect_quantile(const std::string& law, double location, const std::vector<double>& natural, double score);

}  // namespace laplace::model
