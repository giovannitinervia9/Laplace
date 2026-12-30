#pragma once
// Starting values of the coefficients of a lowered model, formulas and named curves included, and the intervals of the
// smooths of a value that the description leaves without one.

#include <laplace/engine/row_model.hpp>
#include <laplace/model/penalty_lowering.hpp>
#include <laplace/model/plain_lowering.hpp>

#include <cstdint>
#include <functional>
#include <vector>

namespace laplace::model {

/// \ingroup model_lowering
/// \brief Builds the engine's model of a lowered model: it writes the compiled law in `spec`, calls
///   engine::build_row_model() and attaches the operations of the law with engine::attach_law().
///
/// The functions below call it on copies of a lowered model whose nodes, reduction and first parameter may differ. A model
/// that it has already written must be accepted again.
using row_model_builder = std::function<engine::row_model(lowered_model&)>;

/// \ingroup model_lowering
/// \brief Starting values of the coordinates of a lowered model, one vector per start, the best first.
///
/// Without formulas and curves they are those of engine::row_model_start_values(). With them, the parameters of the law that
/// read none start from the law. The others are searched one at a time, in the order of the law, by
/// engine::nonlinear_start_values(). In a search:
/// - a formula or curve inside another one, or in a sum, is written into the outer formula, so that the whole value of the
///   parameter is one formula;
/// - a value that has a start already is a constant or a column;
/// - the starts of the description are fixed values, placed on the coefficients of their equation;
/// - coefficients with a law are zero, and held ones have their value.
///
/// Several starts of a search give as many vectors. A recursion has the four starts of the engine, each with the result of the searches.
/// The parameters of a law of several columns, a copula with its margins included, start from the law, but no formula or curve
/// is searched there: each of its parameters needs a start in the description.
/// With a Box-Cox response the search reads \f$y - 1\f$, with a Yeo-Johnson response \f$y\f$, and the exponent starts at 1.
/// \param lowered The model.
/// \param penalties The laws of its coefficients.
/// \param build Builds a model for the engine.
/// \throw laplace::model::model_error With code `missing_statement`, for a mixture, latent classes or hidden states, with or
///   without formulas, and for the parameters of a formula or curve that have no start and that the search does not find; with `contradictory_statement`, for a start of a parameter whose equation has no
///   free coefficient of its own; with `invalid_number`, for a start outside the domain of its link.
/// \throw std::invalid_argument If the law finds no start in the response, as engine::row_model_start_values().
std::vector<std::vector<double>> lowered_start_values(const lowered_model& lowered, const lowered_penalties& penalties,
                                                      const row_model_builder& build);

/// \ingroup model_lowering
/// \brief As lower_plain_model(), but a smooth of a value may lack its option `range`.
///
/// Such a smooth gets the interval of the values that its argument has at the first of lowered_start_values(), widened by a
/// quarter of its length at each end, and lowered_model::decisions says so. If no smooth lacks its range, the result is that of
/// lower_plain_model() and `build` is not called.
/// \param model As in lower_plain_model().
/// \param data As in lower_plain_model().
/// \param rows As in lower_plain_model().
/// \param build Builds a model for the engine.
/// \param free_on_criterion The smooths whose part without a penalty is on the criterion: its coefficients are apart from the others, as
///   lowered_smooth::free_columns says.
/// \throw laplace::model::model_error As lower_plain_model() and lowered_start_values(), and with code `missing_statement` for
///   an argument that has the same value in every row at the start.
lowered_model lower_model_with_ranges(const model_description& model, const data_table& data,
                                      const std::vector<std::int64_t>& rows, const row_model_builder& build,
                                      const smooth_places& free_on_criterion = {});

}  // namespace laplace::model
