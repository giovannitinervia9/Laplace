#pragma once

// The request of a confidence interval, with one of four statistics, and the value of the statistic from the numbers of
// a restricted fit (laplace::engine). Host only; it reads no other header of the library.

#include <cmath>
#include <limits>
#include <optional>
#include <type_traits>
#include <variant>

namespace laplace::engine {

/**
 * \ingroup engine_intervals
 * \brief What the variance of an estimate takes as known.
 */
enum class covariance_kind {
  conditional,                ///< the numbers on the marginal criterion, held at their estimates
  with_criterion_uncertainty  ///< nothing: the uncertainty of the numbers on the criterion is added
};

/**
 * \ingroup engine_intervals
 * \brief The law that the Wald statistic is compared with.
 */
enum class wald_reference {
  chi_squared,   ///< chi-squared with one degree of freedom
  satterthwaite  ///< the square of a Student t, with degrees of freedom estimated from the variance of the variance
};

/// \ingroup engine_intervals
/// \brief The squared distance from the estimate over its variance. It needs no restricted fit.
struct wald_statistic {
  /// The variance used. Empty: `with_criterion_uncertainty` for an interval of a fitted model with `chi_squared`, and
  /// `conditional` with `satterthwaite` and in a fit of break-points, which have no other.
  std::optional<covariance_kind> covariance;
  wald_reference reference = wald_reference::chi_squared;  ///< the law of the statistic
};

/// \ingroup engine_intervals
/// \brief Twice the increase of the minimized function at the restricted fit (likelihood ratio).
struct lrt_statistic {};

/// \ingroup engine_intervals
/// \brief The squared slope at the restricted fit times the variance there (Rao), with the observed information.
struct score_statistic {};

/// \ingroup engine_intervals
/// \brief The slope at the restricted fit times the distance from the estimate (Terrell).
struct gradient_statistic {};

/// \ingroup engine_intervals
/// \brief One of the four statistics, with its options.
using interval_statistic = std::variant<wald_statistic, lrt_statistic, score_statistic, gradient_statistic>;

/**
 * \ingroup engine_intervals
 * \brief The interval to compute: the values of a quantity that a statistic does not reject at a level.
 */
struct interval_request {
  interval_statistic statistic = wald_statistic{};  ///< the statistic; a fit of break-points starts from `lrt_statistic` instead
  double level = 0.95;                              ///< the confidence level, between 0 and 1
  int iteration_budget = 50;                        ///< the largest number of steps of the search of one restricted fit
};

/**
 * \ingroup engine_intervals
 * \brief What a fit hands over about a quantity \f$m = w^\top \varphi\f$ of its free numbers \f$\varphi\f$.
 *
 * Numbers held at a value or at a limit are not part of \f$\varphi\f$: the derivative in them is not zero at a restricted
 * fit. A quantity with weights on held numbers only has no interval.
 *
 * \f$M\f$ is what the fit minimizes. It must be **minus the log-likelihood**, or minus the logarithm of a marginal
 * criterion, and **not twice that**: the factor 2 of the likelihood ratio is in interval_statistic_value().
 * \f$M_p(b)\f$ is the minimum of \f$M\f$ over the \f$\varphi\f$ with \f$m = b\f$, reached at \f$\tilde\varphi\f$.
 */
struct restricted_fit_values {
  double value = 0.0;     ///< \f$M_p(b)\f$
  double slope = 0.0;     ///< \f$M_p'(b)\f$
  double variance = 0.0;  ///< \f$w^\top \{\nabla^2 M(\tilde\varphi)\}^{-1} w = 1 / M_p''(b)\f$; not positive where the profile is not convex
};

/// \ingroup engine_intervals
/// \brief Whether a statistic is a number to compare with a quantile.
enum class interval_statistic_state {
  computed,   ///< the value is that of the statistic
  not_convex  ///< the score statistic at a place where the curvature of the profile is not positive: beyond the end at every level
};

/// \ingroup engine_intervals
/// \brief What interval_statistic_value() returns.
struct interval_statistic_result {
  double value = 0.0;  ///< the statistic; \f$+\infty\f$ with `not_convex`
  interval_statistic_state state = interval_statistic_state::computed;  ///< whether the value is that of the statistic
};

/**
 * \ingroup engine_intervals
 * \brief The statistic of the hypothesis that a quantity has the value \f$b\f$.
 *
 * It is never negative. Where the variance of the restricted fit is not positive or is infinite, the profile is not
 * convex at \f$b\f$, and the score statistic has the state `not_convex`. The likelihood ratio is 0 where the restricted
 * fit is lower than the estimate; a caller compares the two values, since a difference above their accuracy says that
 * the fit did not reach its minimum. The gradient statistic is 0 where the profile decreases away from the estimate.
 * \param statistic Which one.
 * \param distance \f$b - \hat m\f$, with \f$\hat m\f$ the estimate of the quantity.
 * \param at_estimate The numbers of the fit at the estimate; the Wald statistic reads the variance, the likelihood ratio
 *   the value.
 * \param restricted The numbers of the restricted fit; not read by the Wald statistic.
 * \return The statistic and its state. The value is to compare with a chi-squared with one degree of freedom, but for
 *   the place of a break-point with a jump (likelihood_ratio_limit()); it is NaN
 *   for a Wald statistic whose variance is not positive, and where a number that it reads is NaN.
 */
inline interval_statistic_result interval_statistic_value(const interval_statistic& statistic, double distance,
                                                          const restricted_fit_values& at_estimate,
                                                          const restricted_fit_values& restricted = {}) {
  const auto not_negative = [](double t) { return t < 0.0 ? 0.0 : t; };  // keeps a NaN
  return std::visit(
      [&](const auto& s) -> interval_statistic_result {
        using kind = std::decay_t<decltype(s)>;
        if constexpr (std::is_same_v<kind, wald_statistic>) {
          if (!(at_estimate.variance > 0.0)) return {std::numeric_limits<double>::quiet_NaN()};
          return {distance * distance / at_estimate.variance};
        } else if constexpr (std::is_same_v<kind, lrt_statistic>) {
          return {not_negative(2.0 * (restricted.value - at_estimate.value))};
        } else if constexpr (std::is_same_v<kind, score_statistic>) {
          if (restricted.variance <= 0.0 || std::isinf(restricted.variance))
            return {std::numeric_limits<double>::infinity(), interval_statistic_state::not_convex};
          return {restricted.slope * restricted.slope * restricted.variance};
        } else {
          return {not_negative(restricted.slope * distance)};
        }
      },
      statistic);
}

}  // namespace laplace::engine
