// Comparisons of fitted models: their information criteria side by side, and the likelihood ratio test of two of them.
#pragma once

#include <laplace/model/fitted_model.hpp>
#include <laplace/model/result_table.hpp>

#include <optional>
#include <string>
#include <vector>

namespace laplace::model {

/// \ingroup model_fits
/// \brief A fitted model and the name that a table of several of them gives it.
struct named_fitted_model {
  std::string name;  ///< its name
  fitted_model fit;  ///< the fit; a copy costs nothing, because it reads the same fit
};

/// \ingroup model_fits
/// \brief The information criteria of several fits of the same response, one row for each.
///
/// Columns: `fit`, its name; `conditional_aic`, `conditional_aic_corrected`, `conditional_bic`, `marginal_aic` and
/// `marginal_bic`, the values of fitted_model::information_criterion_table(); and `no_marginal_because`. A fit without a
/// criterion has NaN in its column. The two marginal criteria are those of the first fit and of the ones that can be
/// compared with it. The others have NaN, with the reason in `no_marginal_because`: another kind of criterion, other options
/// of the criterion, or other coefficients, or free parts of smooths, that are integrated without a law. A fit by penalized likelihood without a
/// penalty counts as one by the marginal criterion that integrates nothing: its marginal criteria read its likelihood and
/// count its coefficients.
/// A fit whose criterion leaves directions out (event `free_directions_left_out`) has no marginal criterion.
/// \param fits The fits.
/// \param observations As in fitted_model::information_criterion_table(), for every fit.
/// \throw laplace::model::model_error Without fits (code `missing_statement`); for fits that do not have the same rows,
///   responses and weights (code `not_applicable`).
result_table information_criterion_comparison(const std::vector<named_fitted_model>& fits,
                                              std::optional<double> observations = {});

/// \ingroup model_fits
/// \brief The likelihood ratio test of a model against a larger one that contains it.
///
/// The statistic is twice the decrease of the criterion from `smaller` to `larger`. Columns, with one row: `estimation`,
/// `ml` when both are fitted by maximum likelihood and `reml` when they integrate coefficients without a law; `statistic`;
/// `added_coefficients` and `added_hyperparameters`, the numbers that `larger` estimates and `smaller` does not;
/// `reference`, the law of the statistic when the smaller model is true; `p_value`; and `no_p_value_because`. The law is a
/// limit for many rows, or for many levels of the grouping when a variance is added:
/// - with q coefficients more and the same laws of the effects, chi-squared with q degrees of freedom;
/// - with one variance more, and its c covariances, the mixture with weights 1/2 of the chi-squared with q + c and with
///   q + c + 1 degrees of freedom, because the smaller model has the variance at zero, the end of its domain.
///
/// An equation of a hyperparameter of a block of effects is compared with a special case of it, and a random term counts as
/// the declared block with the same effects and constant hyperparameters. Each hyperparameter of such a pair adds the
/// difference of the ranks of its two designs to the degrees of freedom of the chi-squared law, unless the smaller model is
/// at the end of the hyperparameter's domain or a coefficient is shared between hyperparameters.
///
/// With another difference that is only in the larger model, such as two variances, a smooth or a break-point, the p-value is NaN
/// and `no_p_value_because` has the reason. A place common to all the rows counts one in `added_coefficients`.
///
/// Two recursions of one parameter written with score_driven_term() differ only by the terms of their equations and by their lags:
/// with another order, series, scaling or start, neither model contains the other and the test is refused. When only the
/// larger model has the recursion the p-value is NaN, because the persistence has no value where the score has no effect.
///
/// Two models with break-points of each subject are compared by the likelihood that the fit integrated numerically. By weighted
/// points it has an error, `break_point_integration::log_likelihood_error`, and a statistic below zero by less than three
/// standard errors of its own counts as zero.
///
/// The laws hold when every coefficient of the smaller model is estimated in the same way in the larger one. By `reml` the two
/// must therefore integrate the same coefficients without a law, and the test is of variances, or of coefficients that have the
/// role `on_criterion`. Models with other coefficients are compared by `ml`, with that role for every coefficient without a law.
/// A model fitted by the penalized likelihood without a penalty is fitted by `ml`, and is compared with either kind of `ml` fit.
/// A fit whose criterion leaves directions out (event `free_directions_left_out`) is refused.
/// \param smaller The fit of the model that is tested.
/// \param larger The fit of the model that contains it, to the same rows.
/// \throw laplace::model::model_error With code `not_applicable`: if a fit has not converged, the rows, the response, its law,
///   the links or the criteria differ, a penalized likelihood has a penalty, the larger model does not contain the smaller
///   one, or its criterion is worse than that of the smaller one; if only one of the two models has break-points of each
///   subject; or if a restricted likelihood of such a model is known only within more than 0.1.
result_table likelihood_ratio_test(const fitted_model& smaller, const fitted_model& larger);

}  // namespace laplace::model
