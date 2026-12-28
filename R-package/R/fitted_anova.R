# The likelihood ratio test between fitted models.

#' Tests between fitted models and of the terms of one model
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
#'
#' Given a single model, `anova()` tests each term while keeping all other terms in the model.
#' This differs from \code{\link[stats]{anova.lm}}, which adds terms sequentially and tests each term against the ones
#' before it.
#' For an unpenalized term in an equation, let \eqn{\hat{b}} be its vector of estimated coefficients, grouping all
#' coefficients of a factor together, and let \eqn{V} be their covariance matrix from \code{\link{vcov.laplace_fit}}.
#' The test statistic is \eqn{\hat{b}^\top V^{-1} \hat{b}}, which is compared with a chi-squared distribution whose
#' degrees of freedom equal the number of coefficients in \eqn{\hat{b}} (Wald, 1943).
#' Intercepts and coefficients held by `fixed` in \code{\link{laplace_model}} are not tested.
#' When a model includes an interaction, the test of a main effect depends on the contrasts of the factors and on where
#' the other interacting variable is `0`.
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
#' @param ... Additional models fitted by \code{\link{laplace}} to compare with `object`. Omit `...` to test the terms of
#'   `object` alone. Models compared together must share the same response, and either all or none must use the restricted
#'   marginal likelihood.
#'
#' @return With one model, a data frame with one row per term, named like `mu:age`, and columns `statistic`, `df`, and `p`.
#'   With two or more models, a data frame with one row per model and columns `log_likelihood`, `df`, `statistic`, `p`, and
#'   `reference`, which names the reference distribution under the smaller model. The first row has `NA` for `statistic`
#'   and `p`, and `""` for `reference`.
#' @references
#' Wald, A. (1943). Tests of statistical hypotheses concerning several parameters when the number of observations is
#'   large. *Transactions of the American Mathematical Society*, 54(3), 426--482. \doi{10.1090/s0002-9947-1943-0012401-3}
#'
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
#' anova(object = f1)
#' }
#' @importFrom stats anova
#' @name anova.laplace_fit
S7::method(anova, fit_class) <- function(object, ...) {
  where <- "`anova()`"
  fits <- list(object, ...)
  names <- c(deparse1(substitute(object)), dots_text(substitute(list(...))))
  if (length(fits) == 1L) {
    return(term_tests(object, where))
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
  warn_no_test(of_tests("no_p_value_because", ""), where)
  data.frame(
    log_likelihood = vapply(rows, function(r) r$log_likelihood, 0)[order], df = vapply(rows, function(r) r$df, 0)[order],
    statistic = of_tests("statistic", NA_real_), p = of_tests("p_value", NA_real_), reference = of_tests("reference", ""),
    row.names = make.unique(names)
  )
}

warn_no_test <- function(why, where) {
  why <- unique(setdiff(why, ""))
  if (length(why) > 0L) {
    warning(warningCondition(
      paste0(where, ": `p` is missing: ", paste(plain_words(why), collapse = "; "), "."), class = c("laplace_warning_no_test", "laplace_warning"), call = NULL
    ))
  }
}

# A test of each term of one model, with all the others in it: Wald's for the terms without a penalty, whose columns have
# one coefficient each in R and are one term of the library, and that of the library for the others.
term_tests <- function(f, where) {
  check_converged(f, where)
  v <- vcov(f)
  # a coefficient that is held has no variance, and is not tested
  b <- coef(f)[rownames(v)]
  equation <- sub(":.*$", "", names(b))
  column <- substring(names(b), nchar(equation) + 2L)
  linear <- do.call(c, lapply(names(f@data$linear), function(path) {
    labels <- f@data$linear[[path]]$names
    labels <- labels[names(labels) != "(Intercept)"]
    tests <- lapply(labels, function(columns) {
      # an ordinal response has one coefficient for each comparison
      at <- which((equation == path | without_index(equation) == path) & column %in% columns)
      if (length(at) > 0L) joint_test(b[at], v[at, at, drop = FALSE])
    })
    stats::setNames(tests, sprintf("%s:%s", path, names(labels)))
  }))
  linear <- do.call(rbind, linear[!vapply(linear, is.null, TRUE)])
  # ponytail: the libraries before the question `term_tests` do not know it; remove when the package needs one that does
  t <- if (length(f@names$terms) > 0L) {
    tryCatch(ask_fit(f, "term_tests", where = where)$term_tests, laplace_error_invalid_text = function(e) {
      stop_laplace(
        "not_available", paste0("the test of `", f@names$terms[[1L]], "` is not in this version."),
        "Give the model without the term too: `anova(smaller, larger)`.", where
      )
    })
  }
  use <- which(term_key(t$equation, t$term) %in% names(f@names$terms))
  of_library <- data.frame(
    statistic = t$statistic[use], df = t$reference_degrees_of_freedom[use], p = t$p_value[use],
    row.names = unname(f@names$terms[term_key(t$equation, t$term)[use]])
  )
  warn_no_test(t$no_test_because[use], where)
  rbind(data.frame(statistic = numeric(0), df = numeric(0), p = numeric(0)),
        if (!is.null(linear)) stats::setNames(linear, c("statistic", "df", "p")), if (length(use) > 0L) of_library)
}
