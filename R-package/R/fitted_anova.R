# The likelihood ratio test between fitted models.

#' Likelihood ratio test between fitted models
#'
#' Compares two or more nested models fitted by \code{\link{laplace}} using likelihood ratio tests.
#' The models are ordered by `df`, the number of estimated hyperparameters plus the number of unpenalized
#' coefficients, and each model is tested against the preceding one. The unpenalized part of a smooth is
#' counted when it is estimated together with the hyperparameters: under \code{\link{ml}} for every smooth, and under
#' \code{\link{reml}} for the smooths of the parameters other than the mean.
#'
#' For consecutive models with log-likelihoods \eqn{\ell_0} and \eqn{\ell_1} (marginal log-likelihoods when random
#' effects or smooth terms are present, or restricted marginal log-likelihoods after \code{\link{reml}}), the test
#' statistic is
#' \deqn{\Lambda = 2(\ell_1 - \ell_0).}
#' Calling `anova()` on a single model is refused.
#'
#' For nested models adding unconstrained parameters in the interior of the parameter space, \eqn{\Lambda} is compared
#' against a chi-squared distribution (Wilks, 1938).
#' When the larger model adds one variance parameter (such as that of \code{\link{random}}), the null value `0` lies on
#' the boundary of its domain, so the reference distribution is a mixture of chi-squared distributions reported in
#' `reference` (Self and Liang, 1987; Stram and Lee, 1994).
#' For other additions, such as a smooth term, the reference distribution is not known, so `p` is `NA` and a warning of
#' class `laplace_warning_no_test` is raised.
#' When models differ in the number of break-points, the position is not identified under a zero change and the usual
#' chi-squared reference distribution does not hold: use \code{\link{break_point_test}}.
#'
#' Models must all use the restricted marginal likelihood (fitted with \code{\link{reml}} when random effects or smooth
#' terms are present), or none of them may.
#' On the restricted marginal likelihood, they must also share the same unpenalized coefficients and the same
#' \code{\link{s}} and \code{\link{te}} smooths (with the same variables, `by` variable, basis, and `k`) among smooths
#' that have a `by` variable or an unpenalized null space larger than a constant (all except cyclic, Fourier, and
#' order-1 smooths).
#'
#' @section Usage:
#' ```r
#' anova(object, ...)
#' ```
#'
#' @param object A model fitted by \code{\link{laplace}}.
#' @param ... One or more additional models fitted by \code{\link{laplace}} to compare with `object`. They must share the
#'   same response, and either all or none must use the restricted marginal likelihood.
#'
#' @return A data frame with one row per model and columns `log_likelihood`, `df`, `statistic`, `p`, and `reference` (the
#'   reference distribution under the smaller model). The first row has `NA` for `statistic` and `p` and `""` for
#'   `reference`.
#' @references
#' Wilks, S. S. (1938). The large-sample distribution of the likelihood ratio for testing composite hypotheses. *The
#'   Annals of Mathematical Statistics*, 9(1), 60--62. \doi{10.1214/aoms/1177732360}
#'
#' Self, S. G. and Liang, K.-Y. (1987). Asymptotic properties of maximum likelihood estimators and likelihood ratio tests
#'   under nonstandard conditions. *Journal of the American Statistical Association*, 82(398), 605--610.
#'   \doi{10.1080/01621459.1987.10478472}
#'
#' Stram, D. O. and Lee, J. W. (1994). Variance components testing in the longitudinal mixed effects model. *Biometrics*,
#'   50(4), 1171--1177. \doi{10.2307/2533455}
#' @seealso \code{\link{logLik.laplace_fit}}, \code{\link{AIC.laplace_fit}}, \code{\link{BIC.laplace_fit}},
#'   \code{\link{ml}}, \code{\link{reml}}
#' @examples
#' \dontrun{
#' m1 <- laplace_model(
#'   response = weight,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 1 + Time)
#' )
#' m2 <- update(object = m1, formula = list(mu ~ 1 + Time + random(1 | Chick)))
#' f1 <- laplace(model = m1, data = ChickWeight)
#' f2 <- laplace(model = m2, data = ChickWeight)
#' anova(object = f1, f2)
#' }
#' @importFrom stats anova
#' @name anova.laplace_fit
S7::method(anova, fit_class) <- function(object, ...) {
  where <- "`anova()`"
  fits <- list(object, ...)
  names <- c(deparse1(substitute(object)), dots_text(substitute(list(...))))
  if (length(fits) == 1L) {
    stop_laplace(
      "not_available", "a test for each term of one model is not in this version.",
      "Give the model without the term too: `anova(smaller, larger)`.", where
    )
  }
  check_fits(fits, names, where)
  rows <- lapply(fits, likelihood_row, marginal = TRUE, corrected = FALSE, where = where)
  check_comparable(fits, names, rows, where)
  order <- order(vapply(rows, function(r) r$df, 0))
  fits <- fits[order]
  names <- names[order]
  tests <- lapply(seq_along(fits)[-1L], function(i) {
    pair <- c(i - 1L, i)
    ask_fits(fits[pair], "likelihood_ratio_test", where = paste0(where, " of ", paste0("`", names[pair], "`", collapse = " and ")))$likelihood_ratio_test
  })
  of_tests <- function(name, none) c(none, vapply(tests, function(t) t[[name]], none))
  why <- unique(setdiff(of_tests("no_p_value_because", ""), ""))
  if (length(why) > 0L) {
    warning(warningCondition(
      paste0(where, ": `p` is missing: ", paste(plain_words(why), collapse = "; "), "."), class = c("laplace_warning_no_test", "laplace_warning"), call = NULL
    ))
  }
  data.frame(
    log_likelihood = vapply(rows, function(r) r$log_likelihood, 0)[order], df = vapply(rows, function(r) r$df, 0)[order],
    statistic = of_tests("statistic", NA_real_), p = of_tests("p_value", NA_real_), reference = of_tests("reference", ""),
    row.names = make.unique(names)
  )
}
