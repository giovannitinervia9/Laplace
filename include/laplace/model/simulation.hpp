// Draws of the response from a description and the values of its numbers, without a fit.
#pragma once

#include <laplace/model/data_table.hpp>
#include <laplace/model/description.hpp>
#include <laplace/model/prediction_request.hpp>
#include <laplace/model/result_table.hpp>

#include <cstdint>
#include <vector>

namespace laplace::model {

/// \ingroup model_after_fit
/// \brief Draws the response of a model whose numbers are given, without a fit.
///
/// The result is that of fitted_model::simulate() for a fit with these estimates. The names and the scales of `values` are
/// those of start_from(): a coefficient on the scale of its equation, a hyperparameter on its natural scale. Every coefficient
/// that the description does not hold needs a value, those of the smooths included. With simulated_effects::drawn, the
/// default, the effects of the levels need none and one that is given is not read, but every parameter of their law that is
/// not held needs its value; the laws accepted and refused are those of fitted_model::simulate(). With simulated_effects::fitted
/// the effects are those of `values`.
///
/// `data` needs no column of the response, and the values of one that is there are not read, except the labels of a factor
/// that gives the categories, and a missing value where a model with a recursion or hidden states passes through a row
/// without a response. The columns of the limits of a row are read when they are there. Censoring and the weights have no
/// part.
///
/// In a model with a recursion or hidden states the rows of each series are drawn one after the other, each from the law
/// given the responses drawn before it, and each series begins at its first row in `data` with the start of the model. A
/// row whose response column is in `data` and missing there, in a model that goes on without it, has no draw and is missing
/// in the result; the rows after a state that does not exist are missing. The order of the rows has the rules of a fit. The
/// states of a chain are not in the result. A response that is censored or limited by row is refused with a recursion or
/// hidden states.
/// \param model The model.
/// \param data The explanatory variables, the factors and the data fields of the law.
/// \param values The numbers of the model.
/// \param draws How many draws.
/// \param seed The seed; the first draws do not depend on `draws`.
/// \param request The effects and the rows with missing values.
/// \return The columns of fitted_model::simulate().
/// \throw model_error With code `missing_statement` for the numbers without a value, all named, for a hyperparameter with
///   candidate values and for categories without the column that names them; `not_identified` for fewer rows, or trials in all, than
///   categories; `unsupported_combination` for a censored or limited response with a recursion or hidden states;
///   `not_applicable` for a model with break-points and for what fitted_model::simulate() refuses; and as validate().
result_table simulate(const model_description& model, const data_table& data, const std::vector<start_value>& values, int draws,
                      std::uint64_t seed, const simulation_request& request = {});

}  // namespace laplace::model
