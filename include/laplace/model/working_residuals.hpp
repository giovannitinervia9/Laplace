// Working residuals of the rows of a fit on the scale of one linear predictor.
#pragma once

#include <string>

#include <laplace/model/data_table.hpp>
#include <laplace/model/fitted_model.hpp>
#include <laplace/model/result_table.hpp>

namespace laplace::model {

/// \ingroup model_after_fit
/// \brief Working residuals of the rows of a fit on the scale of the linear predictor of one equation.
///
/// For row \f$i\f$ and the linear predictor \f$v\f$ of `equation`, let \f$\ell_i(v)\f$ be the log-density of the row,
/// \f$s_i = \partial \ell_i / \partial v\f$ the score and \f$w_i = \mathrm{E}(-\partial^2 \ell_i / \partial v^2)\f$ the
/// expected information, or \f$-\partial^2 \ell_i / \partial v^2\f$, the observed information, where the law has no expected
/// one. The working residual is \f$r_i = s_i / w_i\f$, at the estimates with the effects of the groupings at theirs. The
/// weight of the row multiplies \f$s_i\f$ and \f$w_i\f$ and cancels in \f$r_i\f$. For the mean of a Gaussian with the
/// identity link \f$r_i = y_i - \mu_i\f$; for a Poisson with the log link \f$r_i = (y_i - \mu_i) / \mu_i\f$. A partial
/// residual is the curve of a term plus the working residual.
///
/// Returns a table with one row for each row of `data`, in their order, and the columns: numbers `residual`; number `weight`
/// (\f$w_i\f$ times the weight of the row: close to zero the residual is large, and a plot can leave it out); text
/// `information` (`expected` or `observed`, the same in every row); and text `no_residual_because` (empty where there is a
/// residual).
/// \param fit The fitted model.
/// \param data The data of the fit, which it does not keep.
/// \param equation The name of the equation, such as `mu`.
/// \return A table with the working residual, weight, information kind and reason for each row of `data`.
/// \throw laplace::model::model_error With code `unknown_name` for an equation that has no coefficients in the fit;
///   `not_applicable` for a fit without an estimate, break-points of each subject, a model with latent classes, hidden
///   states or a recursion, an equation belonging to a break-point, an equation without a linear predictor, a model at the
///   maximum number of groupings, or data that are not those of the fit; `missing_statement` if the library is not started.
result_table working_residuals(const fitted_model& fit, const data_table& data, const std::string& equation);

}  // namespace laplace::model
