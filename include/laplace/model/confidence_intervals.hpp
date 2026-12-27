// Confidence intervals of a fitted model, with any of four statistics: Wald, likelihood ratio, score and gradient.
#pragma once

#include <laplace/engine/interval_request.hpp>
#include <laplace/model/profile.hpp>

#include <vector>

namespace laplace::model {

using engine::gradient_statistic;
using engine::interval_request;
using engine::interval_statistic;
using engine::lrt_statistic;
using engine::score_statistic;
using engine::wald_reference;
using engine::wald_statistic;

/// \ingroup model_fits
/// \brief Wald confidence intervals for every coefficient, hyperparameter and constant parameter of a fit.
///
/// Columns: `equation`, `term`, `name`, `estimate`, `lower` and `upper` (on the natural scale, coefficients with the sign
/// of the description), `covariance`, the kind used, `lower_state`, `upper_state`, `lower_likelihood_ratio` and
/// `upper_likelihood_ratio` (NaN for a Wald interval). The standard errors are those of the tables with the same kind: a
/// request that names none has `covariance_kind::with_criterion_uncertainty`. States: `found`; `no_estimate`, when a quantity is held, at a kink, at a boundary, or has a NaN standard
/// error (both ends NaN).
/// \param fit A fit that reached an estimate.
/// \param request The options; only `wald_statistic` with `wald_reference::chi_squared` is admitted here.
/// \return One row for each coefficient, hyperparameter and constant parameter of the fit.
/// \throw laplace::model::model_error With code `invalid_number` for a level outside (0, 1) or a budget below 1;
///   `not_applicable` when the fit did not reach an estimate, when `request` asks for a statistic other than Wald or for
///   `wald_reference::satterthwaite`.
result_table confidence_intervals(const fitted_model& fit, const interval_request& request = {});

/// \ingroup model_fits
/// \brief Confidence intervals for the named quantities of a fit, with any of the four statistics.
///
/// Columns: `equation`, `term`, `name`, `estimate`, `lower` and `upper` (on the natural scale, coefficients with the sign
/// of the description), `covariance`, the kind of a Wald interval and empty for the other statistics, `lower_state`,
/// `upper_state`, `lower_likelihood_ratio` and `upper_likelihood_ratio` (twice the
/// increase of the minimized function at each found end; NaN for a Wald interval or an end not found).
///
/// States: `found`, an end where the statistic crosses its quantile; `domain_end`, when the function stays below the bound
/// up to the end of the domain, which is then the end of the interval; `not_found`, when the search reached its limit of
/// places; `no_fit_beyond`, when it stopped because no restricted fit reaches a minimum beyond the last place; `below_the_fit`, when a restricted fit is lower than the fit at the estimate (both ends NaN); `from_inflection`,
/// for a score interval whose end lies on a profile that loses convexity below the likelihood-ratio bound; and
/// `no_estimate`, when a Wald interval has no standard error (both ends NaN).
///
/// Each found end is a crossing of the statistic, not surely the only one. `from_inflection` does not say that the
/// likelihood ratio has no end on that side; its absence means that no inflection was seen; the likelihood ratio at the end
/// is what tells.
/// \param fit A fit that reached an estimate.
/// \param data The data of the fit, which it does not keep.
/// \param quantities The quantities to compute intervals for.
/// \param request The statistic, confidence level and iteration budget per restricted fit.
/// \param progress Called after each restricted fit.
/// \return One row per element of `quantities`, in the same order.
/// \throw laplace::model::model_error With code `invalid_number` for a level outside (0, 1) or a budget below 1;
///   `unknown_name` for a quantity the fit does not have; `not_applicable` when the fit did not reach an estimate, when
///   `data` are not those of the fit, for a held quantity, for a Wald or gradient interval at a boundary, for
///   `wald_reference::satterthwaite` outside integrated coefficients of a marginal fit with conditional covariance, or for
///   a restricted fit of an integrated coefficient that is centred, at a kink, or under a kinked penalty.
result_table confidence_intervals(const fitted_model& fit, const data_table& data,
                                  const std::vector<fitted_quantity>& quantities, const interval_request& request = {},
                                  const fit_progress_callback& progress = {});

}  // namespace laplace::model
