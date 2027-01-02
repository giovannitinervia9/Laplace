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
/// \brief Each number with its usual statistic: the likelihood ratio for the place of a break-point common to all the rows
/// and for an average position that is one coefficient, Wald for every other.
struct usual_statistics {
  double level = 0.95;  ///< the confidence level
  int iteration_budget = interval_request{}.iteration_budget;  ///< the most steps of a restricted fit
  explicit usual_statistics(double level, int iteration_budget = interval_request{}.iteration_budget)
      : level(level), iteration_budget(iteration_budget) {}
};

/// \ingroup model_fits
/// \brief Wald confidence intervals for every coefficient, hyperparameter and constant parameter of a fit.
///
/// Columns: `equation`, `term`, `name`, `estimate`, `lower` and `upper` (on the natural scale, coefficients with the sign
/// of the description), `covariance`, the kind used, `lower_state`, `upper_state`, `lower_likelihood_ratio` and
/// `upper_likelihood_ratio` (NaN for a Wald interval), and `note` (empty). The standard errors are those of the tables with
/// the same kind: a request that names none has `covariance_kind::with_criterion_uncertainty`. States: `found`; `no_estimate`,
/// when a quantity is held, at a kink, at a boundary, or has a NaN standard error (both ends NaN).
///
/// The weight of a component, a move between hidden states and the probability of one of several points of mass are
/// probabilities \f$p\f$ that read several coefficients. With \f$s\f$ the standard error of \f$p\f$ in
/// constant_parameter_table() and \f$z\f$ the normal quantile, the ends are those of
/// \f$\operatorname{logit}(p) \pm z\, s / \{p (1 - p)\}\f$, mapped back to probabilities. The table has no row for a
/// probability whose set has an equation with more than a constant.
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
/// A probability that depends on several coefficients, such as a weight among three components, has the Wald interval of the
/// overload without data, and is refused with the code `not_applicable` by the other statistics. With two components or two
/// hidden states each probability is a function of one coefficient, and every statistic gives its interval.
///
/// Columns: `equation`, `term`, `name`, `estimate`, `lower` and `upper` (on the natural scale, coefficients with the sign
/// of the description), `covariance`, the kind of a Wald interval and empty for the other statistics, `lower_state`,
/// `upper_state`, `lower_likelihood_ratio` and `upper_likelihood_ratio` (twice the increase of the minimized function at
/// each found end; NaN for a Wald interval, an end not found, or a place of a common break-point), and `note` (sentences
/// about the confidence set of a place of a common break-point, or about the likelihood used after a fit by the restricted
/// likelihood with break-points of each subject; empty for other quantities).
///
/// A place of a common break-point may have a confidence set of separate pieces, giving one row for each piece in increasing
/// order, or one row with NaN ends when no piece is found; every other quantity gives one row.
///
/// Beside break-points at places common to all the rows the places are searched again at every value that a statistic tries,
/// so an interval takes as many searches as it takes restricted fits. With Satterthwaite's degrees of freedom the places are
/// taken as known.
///
/// With break-points of each subject the Wald errors are those of coefficient_table() and hyper_table(), of the kind
/// `conditional`, which there contain the uncertainty of the numbers on the criterion. The other statistics maximize the
/// marginal likelihood again from the estimates, and after a fit by the restricted likelihood `note` says so; a number on
/// which the restricted likelihood is maximized has only the Wald interval, and so has the effect of a level.
///
/// States: `found`, an end where the statistic crosses its quantile; `domain_end`, when the function stays below the bound
/// up to the end of the domain (for a place of a common break-point, when the first or last place that the search admits
/// is not rejected; for break-points of each subject, the end of a range of 12 on the free scale for a hyperparameter and
/// the ends of the column for an average position), which is then the end of the interval; `not_found`, when the search
/// reached its limit of places (or every fit with a place held failed); `no_fit_beyond`, when it stopped because no
/// restricted fit reaches a minimum beyond the last place; `below_the_fit`, when a restricted fit is lower than the fit at
/// the estimate (both ends NaN); `from_inflection`, for a score interval whose end lies on a profile that loses convexity
/// below the likelihood-ratio bound; `stopped`, when `progress` asked to stop while searching a place of a common
/// break-point or an interval with break-points of each subject (both ends NaN); and `no_estimate`, when a Wald interval has
/// no standard error, for a Wald or gradient interval of a number at a boundary, or when the fit at the places found cannot
/// be repeated (both ends NaN).
///
/// Each found end is a crossing of the statistic, not surely the only one. `from_inflection` does not say that the
/// likelihood ratio has no end on that side; its absence means that no inflection was seen; the likelihood ratio at the end
/// is what tells.
/// \param fit A fit that reached an estimate.
/// \param data The data of the fit, which it does not keep.
/// \param quantities The quantities to compute intervals for.
/// \param request The statistic, confidence level and iteration budget per restricted fit.
/// \param progress Called after each restricted fit, or after each fit of the search for a place of a common break-point.
/// \return Rows in the order of `quantities`: one row per piece for a place of a common break-point, one row for every
///   other quantity.
/// \throw laplace::model::model_error With code `invalid_number` for a level outside (0, 1) or a budget below 1;
///   `unknown_name` for a quantity the fit does not have; `not_applicable` when the fit did not reach an estimate, when
///   `data` are not those of the fit, for a held quantity, for a Wald, score
///   or gradient interval of the place of a common break-point with a jump, for `wald_reference::satterthwaite` outside
///   integrated coefficients of a marginal fit with conditional covariance, or for a restricted fit of an integrated
///   coefficient that is centred, at a kink, or under a kinked penalty.
result_table confidence_intervals(const fitted_model& fit, const data_table& data,
                                  const std::vector<fitted_quantity>& quantities, const interval_request& request,
                                  const fit_progress_callback& progress = {});

/// \ingroup model_fits
/// \brief Confidence intervals for the named quantities of a fit, each with its usual statistic.
///
/// Uses `lrt_statistic` for the place of a break-point common to all the rows and `wald_statistic` for every other quantity;
/// with break-points of each subject, an average position that is one coefficient uses the likelihood ratio too.
/// Columns, rows per quantity, states (`domain_end` and `stopped` included for a place), `note` and errors are as in the
/// overload taking `interval_request`.
/// \param fit A fit that reached an estimate.
/// \param data The data of the fit, which it does not keep.
/// \param quantities The quantities to compute intervals for.
/// \param statistics The confidence level and iteration budget per restricted fit.
/// \param progress Called after each fit of the search for a place of a common break-point.
/// \return Rows in the order of `quantities`: one row per piece for a place of a common break-point, one row for every
///   other quantity.
/// \throw laplace::model::model_error As in the overload taking `interval_request`.
result_table confidence_intervals(const fitted_model& fit, const data_table& data,
                                  const std::vector<fitted_quantity>& quantities,
                                  const usual_statistics& statistics = usual_statistics(0.95),
                                  const fit_progress_callback& progress = {});

}  // namespace laplace::model
