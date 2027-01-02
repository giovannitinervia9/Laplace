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
  parameters,              ///< the parameters of the law, on their natural scale
  link_values,             ///< the values of their equations, before the inverse of the link
  correlations,            ///< the correlations between the columns of the response
  category_probabilities,  ///< the probabilities of the categories of the response
  mean,                    ///< the mean of the response
  variance,                ///< the variance of the response
  quantile,                ///< the quantile of the response at a probability
  probability_at_most,     ///< the probability that the response is at most a number
  predictive_quantile      ///< the quantile of the response when the parameters have the uncertainty of their estimates
};

/// \ingroup model_after_fit
/// \brief Something to compute for every row.
struct predicted_quantity {
  predicted_quantity_kind kind = predicted_quantity_kind::parameters;  ///< what
  double argument = 0.0;                                               ///< the probability of a quantile or of a predictive one, or the number of `probability_at_most`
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
/// \brief The mean of the response: a column `mean`, or `mean(<column>)` for each column of a vector response.
///
/// It is the mean of the law with its bounds, points of mass and components, before censoring and without the window of the
/// row, and not the parameter `mu`. An infinite mean is infinite, and one that does not exist is NaN. For a copula, that of
/// each margin.
inline predicted_quantity predicted_mean() { return {predicted_quantity_kind::mean}; }

/// \ingroup model_after_fit
/// \brief The variance of the response: a column `variance`, or `variance(<column>)` for each column of a vector response, of
/// the law of predicted_mean().
inline predicted_quantity predicted_variance() { return {predicted_quantity_kind::variance}; }

/// \ingroup model_after_fit
/// \brief A quantile of the response: a column `quantile(<probability>)`, or `quantile(<probability>)(<column>)` for each
/// column of a copula, of the law of predicted_mean().
///
/// With a Box-Cox or Yeo-Johnson response it is on the scale of the response, and an end of the response where the law has
/// the quantile beyond the range of the transform.
/// \param probability From 0 to 1, where the quantiles are the ends of the support.
inline predicted_quantity predicted_quantile(double probability) { return {predicted_quantity_kind::quantile, probability}; }

/// \ingroup model_after_fit
/// \brief The probability that the response is at most `bound`: a column `probability(<=<bound>)`, or
/// `probability(<=<bound>)(<column>)` for each column of a copula, of the law of predicted_mean().
/// \param bound The number; not NaN.
inline predicted_quantity predicted_probability_at_most(double bound) {
  return {predicted_quantity_kind::probability_at_most, bound};
}

/// \ingroup model_after_fit
/// \brief The quantile of a new response with the uncertainty of the parameters: a column `predictive_quantile(<probability>)`.
///
/// It is the smallest number \f$q\f$ with \f$E\{F(q \mid \theta)\} \ge p\f$: \f$F\f$ is the distribution function of the law
/// of predicted_mean() at the parameters \f$\theta\f$, and the values of their equations are Gaussian around their
/// estimates, with the covariances of prediction_request::link_covariances. Only for fitted_model::predict(), with the effects at their estimates
/// or at zero. It asks for the standard errors of the other quantities, and has none of its own, since it contains that uncertainty.
/// \param probability From 0 to 1, where the quantiles are the ends of the support.
inline predicted_quantity predicted_predictive_quantile(double probability) {
  return {predicted_quantity_kind::predictive_quantile, probability};
}

/// \ingroup model_after_fit
/// \brief What fitted_model::residual_table() computes from the response \f$y\f$ of a row and its law.
enum class residual_kind {
  quantile,  ///< the standard Gaussian quantile of the probability that the law gives to values up to \f$y\f$
  response,  ///< \f$y\f$ minus the mean
  pearson    ///< the same over the standard deviation
};

/// \ingroup model_after_fit
/// \brief How a prediction reads the effects of the levels of the groupings.
enum class effect_reading {
  conditional,  ///< at their estimates
  at_zero,      ///< all at the centre of their law: zero, or the logarithm of `mu` for a gamma effect
  averaged_over_law  ///< each quantity is its mean over the estimated law of the effects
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
  bool link_covariances = false;  ///< whether the covariances of the link values of each row, two by two, are given; asks for the standard errors
};

/// \ingroup model_after_fit
/// \brief Which effects of the levels of the groupings a simulation has.
enum class simulated_effects {
  drawn,  ///< new ones at each draw, from their law at the estimates of its parameters
  fitted  ///< those of the fit, at every draw
};

/// \ingroup model_after_fit
/// \brief How fitted_model::simulate() draws.
struct simulation_request {
  simulated_effects effects = simulated_effects::drawn;  ///< the effects of the levels
  new_level_rule new_levels = new_level_rule::refuse;    ///< a level that the fit does not have; read only with the effects of the fit
  missing_rule missing = missing_rule::refuse;           ///< as prediction_request::missing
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

/// \ingroup model_after_fit
/// \brief A coefficient and what multiplies it in a sum, by the names that fitted_model::coefficient_table() prints, or, for a
/// coefficient of an equation of a hyperparameter, by those of fitted_model::hyper_table().
struct weighted_coefficient {
  std::string equation;  ///< the equation; empty for a block
  std::string term;      ///< the identifier of the term, or the name of the block
  std::string name;      ///< the label of the coefficient, or the hyperparameter whose equation has it, such as `sd[1]`
  double weight = 1.0;   ///< zero: the coefficient is not read
  std::string of_term{}; ///< the term in the equation of the hyperparameter; empty: a coefficient of the model
  std::string label{};   ///< the label of the coefficient in that equation; empty: a coefficient of the model
};

/// \ingroup model_after_fit
/// \brief What fitted_model::linear_combinations() returns.
struct combination_estimates {
  result_table estimates;          ///< a row for each combination
  std::vector<double> covariance;  ///< their matrix, symmetric, row after row; NaN where a variance does not exist
};

}  // namespace laplace::model
