# Intervals of the estimates, and the tests that make them.

#' Wald test for confidence intervals
#'
#' Builds a Wald test specification that is passed to `test` of \code{\link{confint.laplace_fit}}.
#' It requires no additional model fits.
#'
#' For testing a candidate value \eqn{b} against the estimate \eqn{\hat{m}} with estimated variance \eqn{v(\hat{\varphi})},
#' the Wald statistic is
#' \deqn{W(b) = \frac{(b - \hat{m})^2}{v(\hat{\varphi})}}
#' (Wald, 1943).
#' With \code{\link{infinite_df}}, \eqn{W(b)} is compared with a \eqn{\chi^2_1} distribution.
#' With \code{\link{satterthwaite_df}}, \eqn{W(b)} is compared with the square of a Student t distribution whose degrees of
#' freedom are estimated from the variance of \eqn{v(\hat{\varphi})} (Satterthwaite, 1946; Fai and Cornelius, 1996;
#' Kuznetsova, Brockhoff and Christensen, 2017).
#'
#' @param covariance An object from \code{\link{full_covariance}} or \code{\link{conditional_covariance}}, or `NULL`. If
#'   `NULL` (the default), uses `full_covariance()` with \code{\link{infinite_df}} and `conditional_covariance()` with
#'   \code{\link{satterthwaite_df}}. `full_covariance()` is refused with `satterthwaite_df()`.
#' @param df An object from \code{\link{infinite_df}} or \code{\link{satterthwaite_df}} for the reference distribution of
#'   the Wald statistic. The default is `infinite_df()`.
#'
#' @return A `laplace_test` specification.
#' @references
#' Wald, A. (1943). Tests of statistical hypotheses concerning several parameters when the number of observations is
#'   large. *Transactions of the American Mathematical Society*, 54(3), 426--482. \doi{10.1090/s0002-9947-1943-0012401-3}
#'
#' Satterthwaite, F. E. (1946). An approximate distribution of estimates of variance components. *Biometrics Bulletin*,
#'   2(6), 110--114. \doi{10.2307/3002019}
#'
#' Fai, A. H.-T. and Cornelius, P. L. (1996). Approximate F-tests of multiple degree of freedom hypotheses in generalized
#'   least squares analyses of unbalanced split-plot experiments. *Journal of Statistical Computation and Simulation*,
#'   54(4), 363--378. \doi{10.1080/00949659608811740}
#'
#' Kuznetsova, A., Brockhoff, P. B. and Christensen, R. H. B. (2017). lmerTest package: tests in linear mixed effects
#'   models. *Journal of Statistical Software*, 82(13), 1--26. \doi{10.18637/jss.v082.i13}
#' @seealso \code{\link{confint.laplace_fit}}, \code{\link{lr_test}}, \code{\link{score_test}},
#'   \code{\link{gradient_test}}, \code{\link{satterthwaite_df}}
#' @examples
#' wald_test()
#' wald_test(df = satterthwaite_df())
#' @export
wald_test <- function(covariance = NULL, df = infinite_df()) {
  exact_arguments("wald_test")
  where <- "`wald_test()`"
  check_object(df, df_class, "df", where, "satterthwaite_df()")
  by_t <- df@name == "satterthwaite_df"
  if (is.null(covariance)) covariance <- if (by_t) conditional_covariance() else full_covariance()
  check_object(covariance, covariance_class, "covariance", where, "conditional_covariance()")
  if (by_t && covariance@name != "conditional_covariance") {
    stop_laplace(
      "invalid_value", "`satterthwaite_df()` needs `covariance = conditional_covariance()`.",
      "Write `covariance = conditional_covariance()`, or leave it out.", where, "covariance"
    )
  }
  test_class(name = "wald_test", values = list(covariance = covariance, df = df))
}

#' Likelihood ratio test for confidence intervals
#'
#' Builds a likelihood ratio test specification that is passed to `test` of \code{\link{confint.laplace_fit}}.
#' It refits the model with the target parameter held at candidate values and compares each profiled objective with that
#' of the full fit.
#'
#' Let \eqn{M(\varphi)} be the minimized objective (the negative marginal log-likelihood when random effects or smooth
#' terms are present, or the negative log-likelihood otherwise), with minimum \eqn{M(\hat{\varphi})}, and let
#' \eqn{M_p(b)} be its minimum with the target parameter fixed at \eqn{b}.
#' The likelihood ratio statistic is
#' \deqn{\Lambda(b) = 2\bigl\{M_p(b) - M(\hat{\varphi})\bigr\},}
#' compared with a \eqn{\chi^2_1} distribution (Wilks, 1938).
#' Unlike the Wald, score, and gradient statistics, \eqn{\Lambda(b)} is invariant under monotone reparameterization.
#'
#' @return A `laplace_test` specification.
#' @references
#' Wilks, S. S. (1938). The large-sample distribution of the likelihood ratio for testing composite hypotheses. *The
#'   Annals of Mathematical Statistics*, 9(1), 60--62. \doi{10.1214/aoms/1177732360}
#' @seealso \code{\link{confint.laplace_fit}}, \code{\link{wald_test}}, \code{\link{score_test}},
#'   \code{\link{gradient_test}}, \code{\link{profile.laplace_fit}}
#' @examples
#' lr_test()
#' @export
lr_test <- function() {
  exact_arguments("lr_test")
  test_class(name = "lr_test", values = list())
}

#' Score test for confidence intervals
#'
#' Builds a score test specification that is passed to `test` of \code{\link{confint.laplace_fit}}.
#' It refits the model with the target parameter held at candidate values and evaluates Rao's score statistic at each held
#' value.
#'
#' Let \eqn{M_p(b)} be the minimum of the objective \eqn{M(\varphi)} (negative marginal log-likelihood or negative
#' log-likelihood) with the target parameter \eqn{m = w^\top \varphi} fixed at \eqn{b}, reached at \eqn{\tilde{\varphi}}.
#' With \eqn{v(\tilde{\varphi}) = w^\top \{\nabla^2 M(\tilde{\varphi})\}^{-1} w = 1 / M_p''(b)} from the observed
#' information, the score statistic is
#' \deqn{S(b) = \bigl\{M_p'(b)\bigr\}^2 v(\tilde{\varphi}),}
#' compared with a \eqn{\chi^2_1} distribution (Rao, 1948).
#' Where \eqn{M_p''(b) \le 0}, the statistic is set to \eqn{+\infty}, so the score interval ends before any inflection
#' point of the profile.
#'
#' @return A `laplace_test` specification.
#' @references
#' Rao, C. R. (1948). Large sample tests of statistical hypotheses concerning several parameters with applications to
#'   problems of estimation. *Mathematical Proceedings of the Cambridge Philosophical Society*, 44(1), 50--57.
#'   \doi{10.1017/s0305004100023987}
#' @seealso \code{\link{confint.laplace_fit}}, \code{\link{wald_test}}, \code{\link{lr_test}},
#'   \code{\link{gradient_test}}
#' @examples
#' score_test()
#' @export
score_test <- function() {
  exact_arguments("score_test")
  test_class(name = "score_test", values = list())
}

#' Gradient test for confidence intervals
#'
#' Builds a gradient test specification that is passed to `test` of \code{\link{confint.laplace_fit}}.
#' It refits the model with the target parameter held at candidate values and evaluates Terrell's gradient statistic at
#' each held value.
#'
#' Let \eqn{M_p(b)} be the minimum of the objective \eqn{M(\varphi)} (negative marginal log-likelihood or negative
#' log-likelihood) with the target parameter fixed at \eqn{b}, and let \eqn{\hat{m}} be the full-fit estimate.
#' Terrell's gradient statistic is
#' \deqn{G(b) = \max\bigl\{0,\, M_p'(b)(b - \hat{m})\bigr\},}
#' compared with a \eqn{\chi^2_1} distribution (Terrell, 2002).
#' Because \eqn{M_p'(b)} approaches `0` where the profile flattens, \eqn{G(b)} can cross the quantile and fall back below
#' it.
#'
#' @return A `laplace_test` specification.
#' @references
#' Terrell, G. R. (2002). The gradient statistic. *Computing Science and Statistics*, 34, 206--215.
#' @seealso \code{\link{confint.laplace_fit}}, \code{\link{wald_test}}, \code{\link{lr_test}},
#'   \code{\link{score_test}}
#' @examples
#' gradient_test()
#' @export
gradient_test <- function() {
  exact_arguments("gradient_test")
  test_class(name = "gradient_test", values = list())
}

#' Standard normal reference for the Wald test
#'
#' Builds a degrees-of-freedom specification for `df` of \code{\link{wald_test}} that uses a chi-squared reference
#' distribution with one degree of freedom.
#'
#' For candidate value \eqn{b}, estimate \eqn{\hat{m}}, and variance \eqn{v(\hat{\varphi})},
#' \eqn{(b - \hat{m})^2 / v(\hat{\varphi})} is compared with a \eqn{\chi^2_1} distribution, equivalently
#' \eqn{|b - \hat{m}| / \sqrt{v(\hat{\varphi})}} with a standard normal distribution (Wald, 1943).
#'
#' @return A `laplace_df` specification.
#' @references
#' Wald, A. (1943). Tests of statistical hypotheses concerning several parameters when the number of observations is
#'   large. *Transactions of the American Mathematical Society*, 54(3), 426--482. \doi{10.1090/s0002-9947-1943-0012401-3}
#' @seealso \code{\link{wald_test}}, \code{\link{satterthwaite_df}}, \code{\link{confint.laplace_fit}}
#' @examples
#' infinite_df()
#' @export
infinite_df <- function() {
  exact_arguments("infinite_df")
  df_class(name = "infinite_df", values = list())
}

#' Satterthwaite degrees of freedom for the Wald test
#'
#' Builds a degrees-of-freedom specification for `df` of \code{\link{wald_test}} that compares
#' \eqn{(b - \hat{m})^2 / v(\hat{\varphi})} with the square of a Student t distribution.
#'
#' The degrees of freedom are estimated from the variance of \eqn{v(\hat{\varphi})} using the derivatives of the
#' conditional covariance \eqn{P} with respect to the estimated hyperparameters (Satterthwaite, 1946; Fai and Cornelius,
#' 1996; Kuznetsova, Brockhoff and Christensen, 2017).
#' It applies to coefficients integrated out by Laplace's approximation (such as unpenalized coefficients under
#' \code{\link{reml}}, random effects, and smooth basis coefficients) and requires \code{\link{conditional_covariance}}.
#'
#' @return A `laplace_df` specification.
#' @references
#' Satterthwaite, F. E. (1946). An approximate distribution of estimates of variance components. *Biometrics Bulletin*,
#'   2(6), 110--114. \doi{10.2307/3002019}
#'
#' Fai, A. H.-T. and Cornelius, P. L. (1996). Approximate F-tests of multiple degree of freedom hypotheses in generalized
#'   least squares analyses of unbalanced split-plot experiments. *Journal of Statistical Computation and Simulation*,
#'   54(4), 363--378. \doi{10.1080/00949659608811740}
#'
#' Kuznetsova, A., Brockhoff, P. B. and Christensen, R. H. B. (2017). lmerTest package: tests in linear mixed effects
#'   models. *Journal of Statistical Software*, 82(13), 1--26. \doi{10.18637/jss.v082.i13}
#' @seealso \code{\link{wald_test}}, \code{\link{infinite_df}}, \code{\link{conditional_covariance}},
#'   \code{\link{confint.laplace_fit}}, \code{\link{reml}}
#' @examples
#' satterthwaite_df()
#' @export
satterthwaite_df <- function() {
  exact_arguments("satterthwaite_df")
  df_class(name = "satterthwaite_df", values = list())
}

#' Confidence intervals for model estimates
#'
#' Computes confidence intervals for estimates of a model fitted by \code{\link{laplace}}.
#'
#' By default, intervals are computed for unpenalized coefficients and for estimated hyperparameters (smoothing parameters,
#' standard deviations of random effects, and other penalty parameters).
#' A penalized coefficient, a smooth basis coefficient, or a random effect of a group level can be requested by name in
#' `parm`; a penalty shrinks the estimate, and the interval does not account for that shrinkage.
#'
#' The interval of a hyperparameter is formed on its unconstrained estimation scale (for example \eqn{\log \sigma} for a
#' standard deviation or \eqn{\operatorname{atanh} \rho} for a correlation) and transformed back, so it is not symmetric
#' around the estimate.
#' A precision parameter interval is obtained by inverting the interval endpoints of the standard deviation:
#' \eqn{[1/u^2,\, 1/l^2]}.
#' For \code{\link{lr_test}} (Wilks, 1938), \code{\link{score_test}} (Rao, 1948), and \code{\link{gradient_test}}
#' (Terrell, 2002), the inverted objective \eqn{M} is the negative marginal log-likelihood when random effects or smooth
#' terms are present, or the negative log-likelihood otherwise; only \code{\link{lr_test}} is invariant under monotone
#' reparameterization.
#' Endpoints for \code{\link{wald_test}} use normal or Satterthwaite t quantiles (Wald, 1943; Satterthwaite, 1946), while
#' search-based intervals locate crossings by root-finding along the profile (Venzon and Moolgavkar, 1988).
#'
#' When break-point positions have random effects of a grouping (Muggeo et al., 2014) and a position equation has no
#' explanatory variables, the intercept of that position uses a pre-computed likelihood ratio interval at `level = 0.95`
#' by default, while other estimates use Wald intervals.
#' When break-point positions are common to all rows, the position of a \code{\link{seg}} has by default a Wald interval.
#' The position of a \code{\link{jump}} or \code{\link{jseg}} has no standard error and has by default the likelihood ratio
#' interval; it is `NA` in a fit made with `laplace_control(keep_data = FALSE)`.
#' Name a position in `parm` to compute it with another test.
#' \code{\link{lr_test}} gives the positions that the likelihood ratio test accepts, with the other positions estimated
#' again.
#' For a `seg()` the statistic is compared with the \eqn{\chi^2_1} quantile, for a `jump()` with the quantile of the
#' distribution found by Hansen (2000), 7.352 at `level = 0.95`.
#' For a `jseg()` that distribution is not known: the quantile of a `jump()` is used, with a warning.
#' \code{\link{score_test}} and \code{\link{gradient_test}} give no interval for such a position in `jump()` and `jseg()`,
#' because the likelihood has no derivative there: the state is `"no derivative"`.
#' The accepted positions can form separate intervals: each is a row of the result, numbered in `piece`.
#' For a jump, at most 200 positions, evenly chosen among the values of the variable, are tried first, so with more values
#' a very short separate interval can be missed.
#' After \code{\link{reml}}, when the positions have random effects, the three tests that refit the model use the likelihood
#' of \code{\link{ml}}. They give intervals for the coefficients of the mean, of the changes, and of the positions; the state
#' of the other estimates is `"only a Wald interval"`.
#' With \code{\link{lr_test}}, \code{\link{score_test}}, and \code{\link{gradient_test}}, the model is refitted at several
#' values for each interval. With two or more break-points in a model this can take minutes; press Esc to stop it.
#'
#' The `state` column reports how the endpoints were obtained: `"found"`, `"end of the domain"` (the statistic stays
#' below the quantile up to the boundary, which becomes the endpoint), `"not found"`, `"no fit further on"`, `"no standard
#' error"` (no standard error exists, for instance for a coefficient that a sparse penalty sets to 0; endpoints are
#' `NA`), `"a better fit was found"`
#' (a restricted fit beat the fit; endpoints are `NA`), `"inflection"` (a score interval that ends where the second
#' derivative of the profile becomes zero), `"not computed"`, or `"open"` (a break-point
#' position likelihood does not drop enough within the range of the variable).
#' When the two sides differ, `state` names each side with `"lower: "` or `"upper: "`.
#'
#' @section Usage:
#' ```r
#' confint(object, parm = NULL, level = 0.95, ..., test = NULL)
#' ```
#'
#' @param object A model fitted by \code{\link{laplace}}. A fit that did not converge is refused. A fit made with
#'   `laplace_control(keep_data = FALSE)` is refused by \code{\link{lr_test}}, \code{\link{score_test}},
#'   \code{\link{gradient_test}}, and \code{\link{satterthwaite_df}}.
#' @param parm A character vector of estimate names as returned by \code{\link{coef.laplace_fit}} or hyperparameter
#'   names, or `NULL`. If `NULL` (the default), selects all unpenalized coefficients and estimated hyperparameters (or only
#'   coefficients integrated out by Laplace's approximation with \code{\link{satterthwaite_df}}). Estimates that are held, left out, or chosen among candidates are refused.
#' @param level A finite number strictly between `0` and `1` for the confidence level. The default is `0.95`.
#' @param ... Additional arguments, which are not used. An argument here is an error.
#' @param test An object from \code{\link{wald_test}}, \code{\link{lr_test}}, \code{\link{score_test}}, or
#'   \code{\link{gradient_test}}, or `NULL`. If `NULL` (the default), uses `wald_test()` (and pre-computed likelihood
#'   ratio intervals for the positions of `jump()` and `jseg()`, and for positions with random effects and no
#'   explanatory variables).
#'   When break-point positions have random effects, `conditional_covariance()` gives the same intervals as
#'   `full_covariance()`. `satterthwaite_df()` is
#'   refused in that case, and for hyperparameters and coefficients not integrated out by Laplace's approximation.
#'
#' @return A data frame with columns `parameter`, `estimate`, `piece`, `lower`, `upper`, and `state`. `piece` is `1`, except
#'   for a break-point position whose accepted values form more than one interval: these rows are numbered from `1`.
#'   It is printed with four digits, and `piece` and `state` are printed only where they are not `1` and `"found"`.
#' @references
#' Wald, A. (1943). Tests of statistical hypotheses concerning several parameters when the number of observations is
#'   large. *Transactions of the American Mathematical Society*, 54(3), 426--482. \doi{10.1090/s0002-9947-1943-0012401-3}
#'
#' Wilks, S. S. (1938). The large-sample distribution of the likelihood ratio for testing composite hypotheses. *The
#'   Annals of Mathematical Statistics*, 9(1), 60--62. \doi{10.1214/aoms/1177732360}
#'
#' Rao, C. R. (1948). Large sample tests of statistical hypotheses concerning several parameters with applications to
#'   problems of estimation. *Mathematical Proceedings of the Cambridge Philosophical Society*, 44(1), 50--57.
#'   \doi{10.1017/s0305004100023987}
#'
#' Terrell, G. R. (2002). The gradient statistic. *Computing Science and Statistics*, 34, 206--215.
#'
#' Venzon, D. J. and Moolgavkar, S. H. (1988). A method for computing profile-likelihood-based confidence intervals.
#'   *Applied Statistics*, 37(1), 87--94. \doi{10.2307/2347496}
#'
#' Satterthwaite, F. E. (1946). An approximate distribution of estimates of variance components. *Biometrics Bulletin*,
#'   2(6), 110--114. \doi{10.2307/3002019}
#'
#' Muggeo, V. M. R., Atkins, D. C., Gallop, R. J. and Dimidjian, S. (2014). Segmented mixed models with random
#'   changepoints: a maximum likelihood approach with application to treatment for depression study. *Statistical
#'   Modelling*, 14(4), 293--313. \doi{10.1177/1471082x13504721}
#'
#' Hansen, B. E. (2000). Sample splitting and threshold estimation. *Econometrica*, 68(3), 575--603.
#'   \doi{10.1111/1468-0262.00124}
#' @seealso \code{\link{wald_test}}, \code{\link{lr_test}}, \code{\link{score_test}}, \code{\link{gradient_test}},
#'   \code{\link{profile.laplace_fit}}
#' @examples
#' \dontrun{
#' m <- laplace_model(
#'   response = weight,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 1 + Time + random(1 | Chick))
#' )
#' f <- laplace(model = m, data = ChickWeight, outer_criterion = reml())
#' confint(object = f)
#' confint(
#'   object = f,
#'   parm = "mu:Time",
#'   test = wald_test(df = satterthwaite_df())
#' )
#' }
#' @importFrom stats confint
#' @name confint.laplace_fit
S7::method(confint, fit_class) <- function(object, parm = NULL, level = 0.95, ..., test = NULL) {
  where <- "`confint()`"
  refuse_dots("confint()", ...)
  check_number(level, "level", where, lower = 0, upper = 1, closed = FALSE)
  if (!is.null(test)) check_object(test, test_class, "test", where, "lr_test()")
  check_converged(object, where)
  positions <- position_intervals(object, where)
  by_default <- is.null(test)
  if (by_default) test <- wald_test()
  by_t <- test@name == "wald_test" && test@values$df@name == "satterthwaite_df"
  covariance <- if (test@name == "wald_test") test@values$covariance else full_covariance()
  if (by_t && !is.null(positions)) {
    stop_laplace(
      "not_available", "`satterthwaite_df()` is not available for a model whose break-points have random effects.",
      "Leave `df` out.", where, "test"
    )
  }
  rows <- estimate_rows(object, level, covariance, where)
  common <- common_positions(object, rows$name)
  by_fits <- test@name != "wald_test"
  none <- if (by_fits) without_interval(object, rows, test, positions, common) else rep("", nrow(rows))
  if (is.null(parm)) {
    use <- rows$written & rows$estimated & (rows$integrated | !by_t)
    rows <- rows[use, ]
    none <- none[use]
    if (by_t && nrow(rows) == 0L) {
      stop_laplace(
        "not_applicable", "`satterthwaite_df()` is only for the random effects, the coefficients of smooths and, after `reml()`, those of the mean: this fit has none.",
        "Fit with `outer_criterion = reml()`.", where, "test"
      )
    }
  } else {
    at <- check_estimates(parm, rows, where)
    rows <- rows[at, ]
    none <- ifelse(rows$pair & !rows$first, none[at], "")  # asked by name: the library says why it has none
  }
  # the library has the likelihood ratio intervals of these positions at the level 0.95 from the fit
  of_groups <- rows$name %in% positions$name
  kept <- rows$name %in% positions$name[positions$lower_state != "not_computed"] & level == 0.95 & (by_default || test@name == "lr_test")
  known <- ifelse(kept, match(rows$name, positions$name), NA)
  ends <- c("lower", "upper", "lower_state", "upper_state")
  search <- !kept & !nzchar(none) & (by_fits || by_t)
  kind <- c(wald_test = "Wald", lr_test = "likelihood ratio", score_test = "score", gradient_test = "gradient")[[test@name]]
  if (by_t) kind <- paste0(kind, ", satterthwaite_df()") else if (covariance@name != "full_covariance") kind <- paste0(kind, ", ", covariance@name, "()")
  if (by_default) {
    # a position with a jump has no Wald interval
    search <- !kept & (of_groups | (rows$name %in% common & is.na(rows$lower) & !isTRUE(object@data$without_rows)))
    test <- lr_test()
  }
  if (by_default && any(search | kept)) {
    kind <- if (all(search | kept)) "likelihood ratio" else "Wald (likelihood ratio for the positions of the break-points)"
  }
  rows[nzchar(none), c("lower", "upper")] <- NA_real_
  rows[nzchar(none), c("lower_state", "upper_state")] <- none[nzchar(none)]
  rows[!is.na(known), ends] <- positions[known[!is.na(known)], ends]
  if (any(search)) {
    found <- searched_ends(object, rows[search, ], level, test, by_t, where)
    # the set of a break-point can be made of pieces, one row each
    at <- c(which(!search), which(search)[found$row])
    rows <- rows[at, ]
    rows[seq_along(at) > sum(!search), ends] <- found[ends]
    back <- seq_along(at) > sum(!search) & rows$pair
    rows[back, c("lower", "upper")] <- tanh(rows[back, c("lower", "upper")])
    rows <- rows[order(at), ]
  }
  printed_table(interval_table(rows, rows[ends]), paste0(format(100 * level), "% confidence intervals, ", kind))
}

# The positions of break-points that are one number for all the rows, by their names.
common_positions <- function(f, names) {
  bends <- names(Filter(function(b) length(b$groupings) == 0L, f@names$bends))
  owner <- sub("(:psi\\[[0-9]+\\]):.*$", "\\1", names)
  names[sub(":psi\\[[0-9]+\\]$", "", owner) %in% bends & endsWith(names, "]:(Intercept)") & grepl("psi\\[[0-9]+\\]$", owner) &
    !(owner %in% owner[duplicated(owner)])]
}

# Why a test that refits the model has no interval for an estimate, as a state; "" where it has one.
without_interval <- function(f, rows, test, positions, common) {
  out <- rep("", nrow(rows))
  # the correlation of a pair without the first column, or an entry of a covariance matrix, is not one of the numbers of the library
  out[rows$pair & !rows$first] <- "only_wald"
  # the restricted likelihood is maximized on the numbers that it does not integrate
  if (!is.null(positions) && f@options$outer_criterion@name == "reml") out[!rows$integrated] <- "only_wald"
  if (test@name != "lr_test") {
    jumps <- vapply(sub(":psi\\[.*$", "", common), function(name) break_point_term(f@model, name)$fn != "seg", TRUE)
    out[rows$name %in% common[jumps]] <- "no_derivative"
  }
  out
}

# The likelihood ratio intervals of the positions of the break-points, which the library has at the level 0.95: those of a
# position that is one number for all the rows, the constant of its equation. NULL without break-points, and with positions
# without effects of a grouping, for which it has none. After `break_point_intervals = FALSE` they are `not_computed`.
position_intervals <- function(f, where) {
  t <- ask_fit(f, "break_points", where = where)$break_points
  if (!fit_traits(f@data$model)$break_points) return(NULL)
  t$name <- paste0(f@names$terms[term_key(t$equation, t$term)], ":psi[", t$break_point, "]:(Intercept)")
  t[!nzchar(t$note) | startsWith(t$note, "The option `intervals`"), ]
}

# The rows as the user reads them. The library has the standard deviation where the law is written with a precision.
interval_table <- function(rows, ends) {
  rows[names(ends)] <- ends
  p <- rows$precision
  rows[p, c("estimate", "lower", "upper")] <- 1 / rows[p, c("estimate", "upper", "lower")]^2
  rows[p, c("lower_state", "upper_state")] <- rows[p, c("upper_state", "lower_state")]
  data.frame(
    parameter = rows$name, estimate = rows$estimate, piece = stats::ave(seq_along(rows$name), rows$name, FUN = seq_along), lower = rows$lower, upper = rows$upper,
    state = state_of_ends(rows$lower_state, rows$upper_state)
  )
}

# Every estimate of a fit: its name in R, where the library has it (`equation`, `term`, `label`), its Wald interval, and
# whether it is `written` by the user without a penalty, `estimated`, `integrated` by the criterion, and a `precision`.
estimate_rows <- function(f, level, covariance, where) {
  table <- ask_fit(f, "coefficients", where = where)$coefficients
  hyper <- ask_fit(f, "hyperparameters", where = where)$hyperparameters
  paths <- hyperparameter_paths(hyper, f@names)
  # with break-points of each group every shared number is estimated with the hyperparameters: the two covariances are one
  if (covariance@name == "full_covariance" && !is.null(position_intervals(f, where))) covariance <- conditional_covariance()
  all <- wald_table(f, hyper, level, covariance, where)
  # the coefficients come first, then the hyperparameters, then the parameters that are one number
  n <- nrow(table)
  h <- nrow(hyper)
  stopifnot(identical(all$name[seq_len(n)], table$label), nrow(all) >= n + h)
  out <- all[seq_len(n + h), ]
  names(out)[names(out) == "name"] <- "label"
  out$name <- c(coefficient_paths(table, f@names), paths$path)
  known <- coefficient_rows(f)
  ours <- known$name[!nzchar(known$owner)]
  is_hyper <- rep(c(FALSE, TRUE), c(n, h))
  out$written <- is_hyper | out$name %in% ours
  out$estimated <- !(c(table$state, hyper$state) %in% c("held", "left_out", "chosen"))
  out$integrated <- c(table$role == "integrated", rep(FALSE, h))
  out$precision <- c(rep(FALSE, n), paths$precision)
  # the correlations of the pairs, with `first` where the number of the library is that of the pair itself
  hyper <- with_matrix_entries(hyper, paths, f)
  out$pair <- c(rep(FALSE, n), paths$pair | paths$covariance)
  out$first <- c(rep(FALSE, n), paths$pair) & !grepl(" given ", c(rep("", n), pair_links(f, paths$path)))
  i <- which(paths$pair | paths$covariance)
  half <- stats::qnorm((1 + level) / 2) * hyper$free_standard_error[i]
  out$estimate[n + i] <- hyper$estimate[i]
  back <- function(x) {
    logarithm <- paths$covariance[i] & hyper$free_estimate[i] != hyper$estimate[i]
    ifelse(paths$pair[i], tanh(x), ifelse(logarithm, exp(x), x))
  }
  out$lower[n + i] <- back(hyper$free_estimate[i] - half)
  out$upper[n + i] <- back(hyper$free_estimate[i] + half)
  out[n + i, c("lower_state", "upper_state")] <- ifelse(is.na(half), "no_estimate", "found")
  out <- out[!c(rep(FALSE, n), paths$equation) & !duplicated(out$name), ]
  # in the order of coef(), then the hyperparameters, then what the user did not write
  out <- out[order(match(out$name, c(ours, paths$path))), ]
  rownames(out) <- NULL
  out
}

# The Wald intervals of the library.
# ponytail: it refuses the whole table of a law whose probabilities are constant, such as the weights of a mixture. The table
# is then made here from the standard errors; remove when the library gives it (R76 of the design).
wald_table <- function(f, hyper, level, covariance, where) {
  asked <- library_wald(level, covariance)
  tryCatch(ask_fit(f, "wald_intervals", interval = asked, where = where)$intervals, laplace_error_not_applicable = function(e) {
    if (!grepl("`alr`", conditionMessage(e), fixed = TRUE)) stop(e)
    table <- ask_fit(f, "coefficients", covariance = asked$covariance, where = where)$coefficients
    half <- stats::qnorm((1 + level) / 2) * table$standard_error
    hyper <- with_intervals(cbind(hyper, free_se = hyper$free_standard_error, se = hyper$standard_error), level)
    upper <- c(table$estimate + half, hyper$upper)
    state <- ifelse(is.na(upper), "no_estimate", "found")
    data.frame(
      equation = c(table$equation, hyper$equation), term = c(table$term, hyper$term), name = c(table$label, hyper$name),
      estimate = c(table$estimate, hyper$estimate), lower = c(table$estimate - half, hyper$lower), upper = upper,
      lower_state = state, upper_state = state
    )
  })
}

# The link of each hyperparameter, by its path, as the print of the model has it.
pair_links <- function(f, paths) {
  q <- model_quantities(f@data$model)
  q <- Filter(function(q) q$kind == "hyperparameter", q)
  link <- vapply(q, function(q) q$choices[3L], "")[match(paths, quantity_names(q))]
  ifelse(is.na(link), "", link)
}

library_wald <- function(level, covariance, reference = NULL) {
  members(
    statistic = "wald", level = level, reference = reference,
    covariance = if (covariance@name == "full_covariance") "with_criterion_uncertainty" else "conditional"
  )
}

check_estimates <- function(parm, rows, where, argument = "parm") {
  if (!is.character(parm) || length(parm) == 0L || anyNA(parm)) {
    stop_laplace(
      "invalid_value", paste0("`", argument, "` must be names of coefficients or hyperparameters, as text."), where = where, argument = argument
    )
  }
  at <- match(without_spaces(parm), without_spaces(rows$name))
  if (anyNA(at)) {
    near <- did_you_mean(parm[is.na(at)][1L], rows$name)
    stop_laplace(
      "unknown_name", paste0("the fit has no estimate `", parm[is.na(at)][1L], "`."),
      if (!is.null(near)) {
        paste0("Did you mean `", near, "`?")
      } else {
        paste0("The estimates are ", quoted(rows$name[rows$written & rows$estimated]), ".")
      }, where, argument
    )
  }
  if (!all(rows$estimated[at])) {
    stop_laplace(
      "not_applicable", paste0("`", rows$name[at][!rows$estimated[at]][1L], "` was not estimated, so it has no interval."),
      where = where, argument = argument
    )
  }
  at
}

# The ends that need the data: fits with the value held, or the degrees of freedom of Satterthwaite.
searched_ends <- function(f, rows, level, test, by_t, where) {
  check_rows_kept(f, where)
  if (by_t && !all(rows$integrated)) {
    stop_laplace(
      "not_applicable", paste0(
        "`satterthwaite_df()` is only for the random effects, the coefficients of smooths and, after `reml()`, those of the mean, and `", rows$name[!rows$integrated][1L],
        "` is not one of them."
      ),
      "A fit with `outer_criterion = reml()` has them for the coefficients of the mean.", where, "test"
    )
  }
  interval <- if (by_t) {
    library_wald(level, conditional_covariance(), "satterthwaite")
  } else {
    list(statistic = c(lr_test = "lrt", score_test = "score", gradient_test = "gradient")[[test@name]], level = level)
  }
  of <- lapply(seq_len(nrow(rows)), function(i) list(equation = rows$equation[i], term = rows$term[i], name = rows$label[i]))
  t <- ask_fit(f, "confidence_intervals", of = of, interval = interval, data = f@data, where = where)$intervals
  # what the help page says of the position of a jump is not a warning
  t$note <- trimws(gsub("The limit is [0-9.]+, that of the place of a small jump[.]|[0-9]+ of the [0-9]+ places were tried first: a narrow piece may be missing[.]", "", t$note))
  t$note <- sub("^by the marginal likelihood: the fit is by the restricted one$", "", t$note)
  t$note <- sub("^The law of the statistic", "the distribution of the statistic", t$note)
  t$row <- match(paste(t$equation, t$term, t$name, sep = "\r"), paste(rows$equation, rows$term, rows$label, sep = "\r"))
  for (i in which(nzchar(t$note) & !duplicated(t[c("row", "note")]))) {
    warning(warningCondition(
      paste0(where, ": `", rows$name[t$row[i]], "`: ", plain_words(t$note[i])),
      class = c("laplace_warning_interval", "laplace_warning"), call = NULL
    ))
  }
  t[c("row", "lower", "upper", "lower_state", "upper_state")]
}

check_rows_kept <- function(f, where) {
  if (isTRUE(f@data$without_rows)) {
    stop_laplace(
      "not_applicable", "the fitted model was made with `keep_data = FALSE`, and this needs the rows of the fit.",
      "Fit again with `keep_data = TRUE`.", where
    )
  }
}

state_of_ends <- function(lower, upper) {
  words <- c(
    found = "found", domain_end = "end of the domain", not_found = "not found", below_the_fit = "a better fit was found",
    from_inflection = "inflection", no_estimate = "no standard error", searches_ran_out = "not found", failed = "not found",
    not_computed = "not computed", no_fit_beyond = "no fit further on",
    only_wald = "only a Wald interval", no_derivative = "no derivative"
  )
  said <- function(x) ifelse(x %in% names(words), words[x], x)
  lower <- said(lower)
  upper <- said(upper)
  out <- ifelse(lower == upper, lower, ifelse(
    upper == "found", paste0("lower: ", lower), ifelse(lower == "found", paste0("upper: ", upper), paste0("lower: ", lower, "; upper: ", upper))
  ))
  unname(out)
}
