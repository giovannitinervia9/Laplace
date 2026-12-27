// What is asked of a fitted model on rows of data, and the covariances that it returns. Plain host data on the standard
// library and laplace/model/.
#pragma once

#include <optional>
#include <vector>

#include <laplace/engine/interval_request.hpp>
#include <laplace/model/description.hpp>
#include <laplace/model/plain_lowering.hpp>
#include <laplace/model/result_table.hpp>

namespace laplace::model {

/// \ingroup model_after_fit
/// \brief The kind of a predicted_quantity.
enum class predicted_quantity_kind {
  parameters,             ///< the parameters of the law, on their natural scale
  link_values,            ///< the values of their equations, before the inverse of the link
  correlations,           ///< the correlations between the columns of the response
  category_probabilities  ///< the probabilities of the categories of the response
};

/// \ingroup model_after_fit
/// \brief Something to compute for every row.
struct predicted_quantity {
  predicted_quantity_kind kind = predicted_quantity_kind::parameters;  ///< what
  bool operator==(const predicted_quantity&) const = default;
};

/// \ingroup model_after_fit
/// \brief The parameters of the law: a column for each, with its name, `mu[2]` for the second component of a law with components.
inline predicted_quantity predicted_parameters() { return {predicted_quantity_kind::parameters}; }

/// \ingroup model_after_fit
/// \brief The values of the equations: a column `link(<parameter>)` for each parameter of the law.
inline predicted_quantity predicted_link_values() { return {predicted_quantity_kind::link_values}; }

/// \ingroup model_after_fit
/// \brief The correlations between the columns of the response: a column `correlation(<first>, <second>)` for each pair, in the
/// order of fitted_model::correlation_table(). For a Student t law they are those of its scale matrix, for a copula those of the scores.
inline predicted_quantity predicted_correlations() { return {predicted_quantity_kind::correlations}; }

/// \ingroup model_after_fit
/// \brief The probabilities of the categories of the response: a column `probability[<category>]` for each, in their order.
///
/// For the ordinal law and the multinomial. In a row where the thresholds of a cumulative ordinal law are not in order they do not exist and are NaN.
inline predicted_quantity predicted_category_probabilities() { return {predicted_quantity_kind::category_probabilities}; }

/// \ingroup model_after_fit
/// \brief How a prediction reads the effects of the levels of the groupings.
enum class effect_reading {
  conditional,  ///< at their estimates
  at_zero,      ///< all at zero, the centre of their law
  averaged_over_law  ///< each quantity is its mean over the estimated law of the effects, which must be Gaussian
};

/// \ingroup model_after_fit
/// \brief What fitted_model::predict() computes, and from what.
struct prediction_request {
  std::vector<predicted_quantity> quantities{};         ///< what to compute; empty: predicted_parameters()
  effect_reading effects = effect_reading::conditional;  ///< how the effects of the levels are read
  new_level_rule new_levels = new_level_rule::refuse;   ///< a level that the fit does not have; only with `effects` conditional is a level refused
  missing_rule missing = missing_rule::refuse;          ///< a row with a missing value; `drop_rows` gives a row of NaN in its place, the other two refuse it
  bool standard_errors = false;                         ///< whether every quantity also has a standard error
  std::optional<engine::covariance_kind> covariance{};  ///< what the standard errors take as known, and asks for them; empty: as fitted_model::coefficient_table()
};

/// \ingroup model_after_fit
/// \brief What a covariance of the coefficients takes as known.
using engine::covariance_kind;

/// \ingroup model_after_fit
/// \brief A covariance matrix with the names of its rows.
struct named_covariance {
  result_table names;          ///< a row for each row of the matrix
  std::vector<double> values;  ///< the matrix, symmetric, row after row; NaN where a variance does not exist
};

}  // namespace laplace::model
