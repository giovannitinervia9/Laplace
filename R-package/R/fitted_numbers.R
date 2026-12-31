# What a fitted model gives beside its coefficients: their covariance, the likelihood and the criteria, the effects of the
# groups, the parameters of the rows of the fit and of new rows.

#' Full covariance including hyperparameter uncertainty
#'
#' Builds a covariance specification that accounts for the uncertainty of estimated hyperparameters (smoothing parameters,
#' standard deviations of random effects, and other penalty parameters) and, under \code{\link{ml}}, unpenalized
#' coefficients.
#' It is passed to `covariance` of \code{\link{vcov.laplace_fit}}, \code{\link{confidence_interval}},
#' \code{\link{summary.laplace_fit}}, and \code{\link{wald_test}}.
#'
#' Let \eqn{P = (\mathcal{I} + H_S)^{-1}} be the conditional covariance matrix of the coefficients integrated out by
#' Laplace's approximation (zero for unpenalized coefficients estimated together with the hyperparameters), where
#' \eqn{\mathcal{I}} is the observed information of the log-likelihood at the estimates and \eqn{H_S} is the Hessian of
#' the penalties.
#' Let \eqn{W = (\nabla^2 V)^{-1}} be the inverse Hessian of the negative marginal log-likelihood \eqn{V(u)} over the
#' vector \eqn{u} of estimated hyperparameters and, under \code{\link{ml}}, unpenalized coefficients, and let
#' \eqn{J = \partial \hat{x} / \partial u} be the derivative of the penalized likelihood mode \eqn{\hat{x}}.
#' With `full_covariance()`, the covariance matrix is
#' \deqn{P + J W J^\top}
#' (Kass and Steffey, 1989; Wood, Pya and Säfken, 2016).
#' For a model with break-points whose positions have random effects, it returns the submatrix of \eqn{W} for the shared
#' coefficients.
#'
#' @return A `laplace_covariance` specification.
#' @references
#' Kass, R. E. and Steffey, D. (1989). Approximate Bayesian inference in conditionally independent hierarchical models
#'   (parametric empirical Bayes models). *Journal of the American Statistical Association*, 84(407), 717--726.
#'   \doi{10.1080/01621459.1989.10478825}
#'
#' Wood, S. N., Pya, N. and Säfken, B. (2016). Smoothing parameter and model selection for general smooth models.
#'   *Journal of the American Statistical Association*, 111(516), 1548--1563. \doi{10.1080/01621459.2016.1180986}
#' @seealso \code{\link{conditional_covariance}}, \code{\link{vcov.laplace_fit}}, \code{\link{confidence_interval}},
#'   \code{\link{summary.laplace_fit}}, \code{\link{wald_test}}
#' @examples
#' full_covariance()
#' @export
full_covariance <- function() {
  exact_arguments("full_covariance")
  covariance_class(name = "full_covariance", values = list())
}

#' Conditional covariance treating hyperparameters as known
#'
#' Builds a covariance specification that treats estimated hyperparameters (smoothing parameters, standard deviations of
#' random effects, and other penalty parameters) and unpenalized coefficients estimated by \code{\link{ml}} together
#' with the hyperparameters as
#' fixed at their estimates.
#' It is passed to `covariance` of \code{\link{vcov.laplace_fit}}, \code{\link{confidence_interval}},
#' \code{\link{summary.laplace_fit}}, and \code{\link{wald_test}}.
#'
#' With `conditional_covariance()`, the covariance matrix is
#' \deqn{P = (\mathcal{I} + H_S)^{-1},}
#' where \eqn{\mathcal{I}} is the observed information of the log-likelihood at the estimates and \eqn{H_S} is the
#' Hessian of the penalties (Kass and Steffey, 1989; Wood, Pya and Säfken, 2016).
#' Any coefficient estimated together with the hyperparameters, such as an unpenalized coefficient under
#' \code{\link{ml}},
#' is held fixed at its estimate and is omitted from the matrix.
#'
#' @return A `laplace_covariance` specification.
#' @references
#' Kass, R. E. and Steffey, D. (1989). Approximate Bayesian inference in conditionally independent hierarchical models
#'   (parametric empirical Bayes models). *Journal of the American Statistical Association*, 84(407), 717--726.
#'   \doi{10.1080/01621459.1989.10478825}
#'
#' Wood, S. N., Pya, N. and Säfken, B. (2016). Smoothing parameter and model selection for general smooth models.
#'   *Journal of the American Statistical Association*, 111(516), 1548--1563. \doi{10.1080/01621459.2016.1180986}
#' @seealso \code{\link{full_covariance}}, \code{\link{vcov.laplace_fit}}, \code{\link{confidence_interval}},
#'   \code{\link{summary.laplace_fit}}, \code{\link{wald_test}}
#' @examples
#' conditional_covariance()
#' @export
conditional_covariance <- function() {
  exact_arguments("conditional_covariance")
  covariance_class(name = "conditional_covariance", values = list())
}

#' Covariance matrix of the coefficients
#'
#' Returns the covariance matrix of the estimates produced by \code{\link{coef.laplace_fit}}.
#'
#' The matrix excludes coefficients that are held or left out.
#' With \code{\link{full_covariance}} it includes the coefficients of the equations of hyperparameters, such as
#' `sigma ~ 1 + treated` in the `subformulas` of \code{\link{random}}. A hyperparameter without an equation is not in it:
#' \code{\link{summary.laplace_fit}} shows its standard error.
#'
#' Let \eqn{\mathcal{I}} be the observed information of the log-likelihood at the estimates, and let \eqn{H_S} be the
#' Hessian of the penalties.
#' With \code{\link{conditional_covariance}}, the covariance matrix is \eqn{P = (\mathcal{I} + H_S)^{-1}}.
#' It holds estimated hyperparameters and, under \code{\link{ml}}, unpenalized coefficients fixed.
#'
#' For \code{\link{full_covariance}}, let \eqn{u} be the vector of estimated hyperparameters or of the coefficients of their
#' equations and, under \code{\link{ml}},
#' unpenalized coefficients.
#' Let \eqn{V(u)} be the negative marginal log-likelihood, \eqn{W = (\nabla^2 V)^{-1}} be its inverse Hessian, and
#' \eqn{J = \partial \hat{x} / \partial u} be the derivative of the penalized likelihood mode \eqn{\hat{x}}.
#' The covariance matrix is \eqn{P + J W J^\top} (Kass and Steffey, 1989; Wood, Pya and Säfken, 2016).
#'
#' @section Usage:
#' ```r
#' vcov(object, ..., all = FALSE, covariance = full_covariance(), long = FALSE)
#' ```
#'
#' @param object A model fitted by \code{\link{laplace}}. A fit that did not converge is refused.
#' @param ... Additional arguments, which are not used. An argument here is an error.
#' @param all If `TRUE`, includes smooth basis coefficients and random effects of groups in the matrix. If `FALSE`, omits
#'   them. `TRUE` is refused for a model with break-points whose positions have random effects, because only the covariance
#'   of the shared coefficients is available.
#' @param covariance An object from \code{\link{full_covariance}} or \code{\link{conditional_covariance}}. The default is
#'   `full_covariance()`.
#' @param long If `TRUE`, returns a data frame with one row for each variance and covariance. If `FALSE`, returns a matrix.
#'
#' @return When `long = FALSE`, a numeric matrix named by the coefficients.
#'   When `long = TRUE`, a data frame with columns `parameter_1`, `parameter_2`, and `covariance`, listing the variances
#'   first and then each covariance once.
#'   Entries are `NA` for:
#'   - coefficients that a sparse penalty sets to 0;
#'   - coefficients of a mixture component to which almost no row belongs;
#'   - coefficients not determined by the data;
#'   - coefficients that go to infinity;
#'   - coefficients at a boundary of their domain;
#'   - positions of a \code{\link{jump}} or \code{\link{jseg}}, which have no standard error.
#' @references
#' Kass, R. E. and Steffey, D. (1989). Approximate Bayesian inference in conditionally independent hierarchical models
#'   (parametric empirical Bayes models). *Journal of the American Statistical Association*, 84(407), 717--726.
#'   \doi{10.1080/01621459.1989.10478825}
#'
#' Wood, S. N., Pya, N. and Säfken, B. (2016). Smoothing parameter and model selection for general smooth models.
#'   *Journal of the American Statistical Association*, 111(516), 1548--1563. \doi{10.1080/01621459.2016.1180986}
#' @seealso \code{\link{coef.laplace_fit}}, \code{\link{full_covariance}}, \code{\link{conditional_covariance}},
#'   \code{\link{summary.laplace_fit}}, \code{\link{convergence}}
#' @examples
#' \dontrun{
#' m <- laplace_model(
#'   response = weight,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 1 + Time + random(1 | Chick))
#' )
#' f <- laplace(model = m, data = ChickWeight)
#' vcov(object = f)
#' vcov(object = f, covariance = conditional_covariance(), long = TRUE)
#' }
#' @importFrom stats vcov
#' @name vcov.laplace_fit
S7::method(vcov, fit_class) <- function(object, ..., all = FALSE, covariance = full_covariance(), long = FALSE) {
  where <- "`vcov()`"
  refuse_dots("vcov()", ...)
  all <- check_flag(all, "all", where)
  check_flag(long, "long", where)
  check_object(covariance, covariance_class, "covariance", where, "conditional_covariance()")
  check_converged(object, where)
  rows <- coefficient_rows(object)
  if (!all) rows <- rows[!is_smooth_or_effect(rows, object), ]
  rows <- rows[!(rows$state %in% c("held", "left_out")), ]
  full <- covariance@name == "full_covariance"
  if (!full) rows <- rows[rows$role != "on_criterion", ]
  if (nrow(rows) == 0L) return(long_covariance(matrix(numeric(0), 0L, 0L), long))
  if (any(rows$of_hyper)) {
    # each coefficient as a combination of itself alone: the question `covariance` would bring all the effects of the term too
    one <- diag(nrow(rows))
    dimnames(one) <- list(rows$name, rows$name)
    return(long_covariance(combination_covariance(object, one, covariance, where), long))
  }
  # with break-points of each subject the library has the covariance of the numbers on the criterion only, and the
  # coefficients that the subjects share are among them
  t <- if (full && fit_traits(object@data$model)$break_points && all(rows$role == "on_criterion")) {
    shared_covariance(object, where)
  } else ask_fit(
    object, "covariance", kind = if (full) "with_criterion_uncertainty" else "conditional",
    terms = if (!all) as.list(unique(rows$term)), where = where
  )
  values <- as.matrix(t$values)
  names <- coefficient_paths(t$names, object@names)
  dimnames(values) <- list(names, names)
  # the library leaves out the position of a jump, which has no standard error: its entries are NA
  at <- match(rows$name, names)
  out <- values[at, at, drop = FALSE]
  dimnames(out) <- list(rows$name, rows$name)
  long_covariance(out, long)
}

# The covariance of the numbers on the criterion, without the hyperparameters.
shared_covariance <- function(f, where) {
  t <- ask_fit(f, "criterion_covariance", where = where)
  known <- ask_fit(f, "coefficients")$coefficients
  key <- function(equation, term, label) paste(equation, term, label, sep = "\r")
  own <- key(t$names$equation, t$names$term, t$names$name) %in% key(known$equation, known$term, known$label)
  list(
    names = data.frame(equation = t$names$equation, term = t$names$term, label = t$names$name)[own, ],
    values = as.matrix(t$values)[own, own, drop = FALSE]
  )
}

long_covariance <- function(v, long) {
  if (!long) return(v)
  n <- nrow(v)
  # the variances, then the upper triangle by rows
  i <- c(seq_len(n), rep(seq_len(n), n - seq_len(n)))
  j <- c(seq_len(n), unlist(lapply(seq_len(n), function(k) seq_len(n)[seq_len(n) > k])))
  data.frame(parameter_1 = as.character(rownames(v)[i]), parameter_2 = as.character(rownames(v)[j]), covariance = v[cbind(i, j)])
}

check_converged <- function(f, where) {
  ended <- convergence(f)
  if (ended@state == "not_converged") {
    stop_laplace("not_applicable", "the fit did not converge, so its estimates have no covariance.",
                 "`convergence()` says how it ended.", where)
  }
}

# Whether a criterion estimated something, with its uncertainty.
has_criterion <- function(f) {
  any(ask_fit(f, "coefficients")$coefficients$role == "on_criterion") ||
    (value_of_row(ask_fit(f, "certificate")$summary, "route") == "marginal_criterion" &&
       any(ask_fit(f, "hyperparameters")$hyperparameters$state %in% c("estimated", "boundary", "infinite")))
}

# ---------------------------------------------------------------- the likelihood and the criteria

#' Log-likelihood of a fit
#'
#' Returns the log-likelihood of a model fitted by \code{\link{laplace}}.
#'
#' With random effects or smooth terms, `marginal = TRUE` returns \eqn{-V(\hat{u})}, the Laplace approximation to the
#' marginal log-likelihood (Skaug and Fournier, 2006; Wood, 2011), or the restricted marginal log-likelihood after
#' \code{\link{reml}} (Harville, 1974), which also integrates out the unpenalized coefficients of the mean.
#' The negative marginal log-likelihood is
#' \deqn{V(u) = F(\hat{x}; u) + \tfrac{1}{2}\log|H| - \tfrac{q}{2}\log(2\pi),}
#' where \eqn{F(\hat{x}; u)} is the penalized negative log-likelihood at the penalized likelihood mode \eqn{\hat{x}},
#' \eqn{H = \mathcal{I} + H_S} is its observed Hessian over the \eqn{q} coefficients integrated out by Laplace's
#' approximation (or the expected information \eqn{I_E} when selected with \code{\link{expected_info}}), \eqn{\mathcal{I}}
#' is the observed information of the log-likelihood, \eqn{H_S} is the Hessian of the penalties, and \eqn{u} holds the
#' estimated hyperparameters and any unpenalized coefficients estimated together with the hyperparameters.
#' Its `df` is \eqn{A}, the number of estimated hyperparameters (including any at a boundary) plus the number of
#' unpenalized coefficients. The unpenalized part of a smooth is
#' counted when it is estimated together with the hyperparameters: under \code{\link{ml}} for every smooth, and under
#' \code{\link{reml}} for the smooths of the parameters other than the mean.
#'
#' With `marginal = FALSE`, `logLik()` returns the conditional log-likelihood given the estimated random effects and smooth
#' coefficients, and `df` is the effective degrees of freedom \eqn{\tau} treating estimated hyperparameters as fixed.
#' Let \eqn{P = H^{-1}} (zero for held coefficients and for coefficients that a sparse penalty sets to 0),
#' \eqn{J = \partial\hat{x}/\partial u}, and \eqn{W = (\nabla^2 V)^{-1}} (zero at a boundary).
#' Then
#' \deqn{\tau = \sum_{j \in \mathcal{A}} (P \mathcal{I})_{jj} + \sum_{j \in \mathcal{C}} (J W J^\top \mathcal{I})_{jj}}
#' (Wood, Pya and Säfken, 2016), where \eqn{\mathcal{A}} is the set of coefficients integrated out by Laplace's
#' approximation and \eqn{\mathcal{C}} is the set of unpenalized coefficients estimated together with the
#' hyperparameters.
#' Models without random effects or smooth terms have only the ordinary log-likelihood.
#'
#' @section Usage:
#' ```r
#' logLik(object, ..., marginal = TRUE)
#' ```
#'
#' @param object A model fitted by \code{\link{laplace}}.
#' @param ... Additional arguments, which are not used. An argument here is an error.
#' @param marginal If `TRUE` (the default), uses the marginal log-likelihood with random effects and smooth coefficients
#'   integrated out (the restricted marginal log-likelihood after \code{\link{reml}}). If `FALSE`, uses the conditional
#'   log-likelihood given their estimates. Models without random effects or smooth terms have only the ordinary
#'   log-likelihood.
#'
#' @return The log-likelihood value with class `c("laplace_logLik", "logLik")` and attributes `df` (degrees of
#'   freedom), `nobs` (number of rows used), `likelihood` (`"marginal"`, `"restricted"`, or `"conditional"`), and
#'   `only_one` (`TRUE` when the model has no random effects or smooth terms).
#' @references
#' Skaug, H. J. and Fournier, D. A. (2006). Automatic approximation of the marginal likelihood in non-Gaussian
#'   hierarchical models. *Computational Statistics & Data Analysis*, 51(2), 699--709. \doi{10.1016/j.csda.2006.03.005}
#'
#' Harville, D. A. (1974). Bayesian inference for variance components using only error contrasts. *Biometrika*, 61(2),
#'   383--385. \doi{10.1093/biomet/61.2.383}
#'
#' Wood, S. N. (2011). Fast stable restricted maximum likelihood and marginal likelihood estimation of semiparametric
#'   generalized linear models. *Journal of the Royal Statistical Society Series B: Statistical Methodology*, 73(1),
#'   3--36. \doi{10.1111/j.1467-9868.2010.00749.x}
#'
#' Wood, S. N., Pya, N. and Säfken, B. (2016). Smoothing parameter and model selection for general smooth models.
#'   *Journal of the American Statistical Association*, 111(516), 1548--1563. \doi{10.1080/01621459.2016.1180986}
#' @seealso \code{\link{AIC.laplace_fit}}, \code{\link{BIC.laplace_fit}}, \code{\link{anova.laplace_fit}},
#'   \code{\link{ml}}, \code{\link{reml}}
#' @examples
#' \dontrun{
#' m <- laplace_model(
#'   response = weight,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 1 + Time + random(1 | Chick))
#' )
#' f <- laplace(model = m, data = ChickWeight)
#' logLik(object = f)
#' logLik(object = f, marginal = FALSE)
#' }
#' @importFrom stats logLik AIC BIC
#' @name logLik.laplace_fit
S7::method(logLik, fit_class) <- function(object, ..., marginal = TRUE) {
  refuse_dots("logLik()", ...)
  row <- likelihood_row(object, marginal, corrected = FALSE, where = "`logLik()`")
  structure(
    row$log_likelihood, df = row$df, nobs = nobs(object), likelihood = row$likelihood, only_one = row$only_one, class = c("laplace_logLik", "logLik")
  )
}

#' @exportS3Method base::print
print.laplace_logLik <- function(x, ...) {
  cat("log-likelihood", if (!attr(x, "only_one")) paste0(", ", attr(x, "likelihood")), ": ", format(as.numeric(x), digits = 7L), " (df = ",
      format(attr(x, "df"), digits = 4L), ")\n", sep = "")
  invisible(x)
}

#' Akaike information criterion of fitted models
#'
#' Returns the Akaike information criterion (AIC) for one or more models fitted by \code{\link{laplace}}.
#'
#' The criterion is
#' \deqn{\mathrm{AIC} = k \cdot \mathrm{df} - 2\ell,}
#' where \eqn{k} is the penalty weight per degree of freedom, \eqn{\mathrm{df}} is the degrees of freedom, and \eqn{\ell}
#' is the log-likelihood (Akaike, 1974).
#' With `marginal = TRUE`, \eqn{\ell = -V(\hat{u})} is the Laplace marginal log-likelihood (restricted marginal
#' log-likelihood after \code{\link{reml}}) and \eqn{\mathrm{df} = A} is the number of estimated hyperparameters
#' (including any at a boundary) plus the number of unpenalized coefficients. The unpenalized part of a smooth is
#' counted when it is estimated together with the hyperparameters: under \code{\link{ml}} for every smooth, and under
#' \code{\link{reml}} for the smooths of the parameters other than the mean.
#'
#' With `marginal = FALSE`, \eqn{\ell} is the conditional log-likelihood given the estimated coefficients (Vaida and
#' Blanchard, 2005; Hodges and Sargent, 2001).
#' Define \eqn{\mathcal{I}}, \eqn{P = (\mathcal{I} + H_S)^{-1}} (zero for held coefficients and for coefficients that
#' a sparse penalty sets to 0), \eqn{J = \partial\hat{x}/\partial u}, \eqn{W = (\nabla^2 V)^{-1}} (zero at a
#' boundary), \eqn{\mathcal{A}}, and
#' \eqn{\mathcal{C}} as in \code{\link{logLik.laplace_fit}}.
#' For `corrected = FALSE`,
#' \deqn{\mathrm{df} = \tau = \sum_{j \in \mathcal{A}} (P \mathcal{I})_{jj} + \sum_{j \in \mathcal{C}} (J W J^\top \mathcal{I})_{jj}.}
#' For `corrected = TRUE` (the default),
#' \deqn{\mathrm{df} = \tau^c = \sum_j \bigl((P + J W J^\top)\mathcal{I}\bigr)_{jj},}
#' which adds a term for the uncertainty of the estimated smoothing parameters, standard deviations of the random effects,
#' and other hyperparameters (Wood, Pya and Säfken, 2016).
#'
#' Several fits can be compared only if they share the same response and either all or none use the restricted marginal
#' likelihood (fitted with \code{\link{reml}} when random effects or smooth terms are present, with `marginal = TRUE`).
#' On the restricted marginal likelihood, they must also share the same unpenalized coefficients and the same `s()` and
#' `te()` smooths (with the same variables, `by` variable, basis, and `k`) among smooths that have a `by` variable or an
#' unpenalized null space larger than a constant (all except cyclic, Fourier, and order-1 smooths), because integrating
#' that null space adds a basis-dependent constant.
#'
#' With few rows for each level, the comparison of \code{\link{gaussian_copula}} and \code{\link{student_t_copula}} for
#' random effects can choose the first when the second is true: see \code{\link{joint_random}}.
#'
#' @section Usage:
#' ```r
#' AIC(object, ..., k = 2, marginal = TRUE, corrected = TRUE)
#' ```
#'
#' @param object A model fitted by \code{\link{laplace}}.
#' @param ... Additional models fitted by \code{\link{laplace}} to compare with `object`. They must have the same
#'   response, and either all or none must use the restricted marginal likelihood.
#' @param k A non-negative finite number for the penalty weight per degree of freedom. The default is `2`.
#' @param marginal If `TRUE` (the default), uses the marginal likelihood with random effects and smooth coefficients
#'   integrated out (the restricted marginal likelihood after \code{\link{reml}}). If `FALSE`, uses the conditional
#'   likelihood given their estimates. Models without random effects or smooth terms have only the ordinary log-likelihood.
#' @param corrected With `marginal = FALSE`, `TRUE` adds to `df` a term for the uncertainty of the estimated smoothing
#'   parameters, standard deviations of the random effects, and other hyperparameters (Wood, Pya and Säfken, 2016), using
#'   \eqn{\tau^c}. `FALSE` computes `df` as if they were known, using \eqn{\tau}, which favours models with more random
#'   effects. Ignored when `marginal = TRUE`. The default is `TRUE`.
#'
#' @return A single number when only `object` is given, or a data frame with one row per fit and columns `likelihood`, `df`,
#'   and `AIC` when several fits are given.
#'   `likelihood` is `""` for a model without random effects and smooths, which has only one likelihood.
#' @references
#' Akaike, H. (1974). A new look at the statistical model identification. *IEEE Transactions on Automatic Control*, 19(6),
#'   716--723. \doi{10.1109/tac.1974.1100705}
#'
#' Vaida, F. and Blanchard, S. (2005). Conditional Akaike information for mixed-effects models. *Biometrika*, 92(2),
#'   351--370. \doi{10.1093/biomet/92.2.351}
#'
#' Wood, S. N., Pya, N. and Säfken, B. (2016). Smoothing parameter and model selection for general smooth models.
#'   *Journal of the American Statistical Association*, 111(516), 1548--1563. \doi{10.1080/01621459.2016.1180986}
#'
#' Hodges, J. S. and Sargent, D. J. (2001). Counting degrees of freedom in hierarchical and other richly-parameterised
#'   models. *Biometrika*, 88(2), 367--379. \doi{10.1093/biomet/88.2.367}
#' @seealso \code{\link{BIC.laplace_fit}}, \code{\link{logLik.laplace_fit}}, \code{\link{anova.laplace_fit}},
#'   \code{\link{aic}}, \code{\link{reml}}
#' @examples
#' \dontrun{
#' m <- laplace_model(
#'   response = weight,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 1 + Time + random(1 | Chick))
#' )
#' f1 <- laplace(model = m, data = ChickWeight)
#' m2 <- update(object = m, formula = list(mu ~ 1 + Time))
#' f2 <- laplace(model = m2, data = ChickWeight)
#' AIC(object = f1, k = 2)
#' AIC(object = f1, f2)
#' }
#' @name AIC.laplace_fit
S7::method(AIC, fit_class) <- function(object, ..., k = 2, marginal = TRUE, corrected = TRUE) {
  where <- "`AIC()`"
  k <- check_number(k, "k", where, lower = 0)
  corrected <- check_flag(corrected, "corrected", where)
  criterion_of_fits(
    list(object, ...), c(deparse1(substitute(object)), dots_text(substitute(list(...)))), "AIC", where,
    function(f) likelihood_row(f, marginal, corrected, where), function(f, row) k
  )
}

#' Bayesian information criterion of fitted models
#'
#' Returns the Bayesian information criterion (BIC) for one or more models fitted by \code{\link{laplace}}.
#'
#' The criterion is
#' \deqn{\mathrm{BIC} = \log(n) \cdot \mathrm{df} - 2\ell,}
#' where \eqn{n} is the number of observations, \eqn{\mathrm{df}} is the degrees of freedom, and \eqn{\ell} is the
#' log-likelihood (Schwarz, 1978; Delattre, Lavielle and Poursat, 2014).
#' With `marginal = TRUE`, \eqn{\ell = -V(\hat{u})} is the Laplace marginal log-likelihood (restricted marginal
#' log-likelihood after \code{\link{reml}}) and \eqn{\mathrm{df} = A} is the number of estimated hyperparameters
#' (including any at a boundary) plus the number of unpenalized coefficients. The unpenalized part of a smooth is
#' counted when it is estimated together with the hyperparameters: under \code{\link{ml}} for every smooth, and under
#' \code{\link{reml}} for the smooths of the parameters other than the mean.
#'
#' With `marginal = FALSE`, \eqn{\ell} is the conditional log-likelihood given the estimated coefficients and
#' \deqn{\mathrm{df} = \tau = \sum_{j \in \mathcal{A}} (P \mathcal{I})_{jj}
#'   + \sum_{j \in \mathcal{C}} (J W J^\top \mathcal{I})_{jj},}
#' which treats estimated hyperparameters as fixed rather than using the corrected \eqn{\tau^c} (Hodges and Sargent,
#' 2001; Wood, Pya and Säfken, 2016), with \eqn{\mathcal{I}}, \eqn{P}, \eqn{J}, \eqn{W}, \eqn{\mathcal{A}}, and
#' \eqn{\mathcal{C}} as in \code{\link{logLik.laplace_fit}}.
#'
#' Several fits can be compared only if they share the same response and either all or none use the restricted marginal
#' likelihood (fitted with \code{\link{reml}} when random effects or smooth terms are present, with `marginal = TRUE`).
#' On the restricted marginal likelihood, they must also share the same unpenalized coefficients and the same `s()` and
#' `te()` smooths (with the same variables, `by` variable, basis, and `k`) among smooths that have a `by` variable or an
#' unpenalized null space larger than a constant (all except cyclic, Fourier, and order-1 smooths), because integrating
#' that null space adds a basis-dependent constant.
#'
#' @section Usage:
#' ```r
#' BIC(object, ..., marginal = TRUE, observations = NULL)
#' ```
#'
#' @param object A model fitted by \code{\link{laplace}}.
#' @param ... Additional models fitted by \code{\link{laplace}} to compare with `object`. They must have the same
#'   response, and either all or none must use the restricted marginal likelihood.
#' @param marginal If `TRUE` (the default), uses the marginal likelihood with random effects and smooth coefficients
#'   integrated out (the restricted marginal likelihood after \code{\link{reml}}). If `FALSE`, uses the conditional
#'   likelihood given their estimates. Models without random effects or smooth terms have only the ordinary log-likelihood.
#' @param observations A positive finite number for the observation count \eqn{n} in \eqn{\log(n)}, or `NULL`. If `NULL`
#'   (the default), uses the number of rows used in the fit, or the sum of their weights when weights are supplied.
#'
#' @return A single number when only `object` is given, or a data frame with one row per fit and columns `likelihood`, `df`,
#'   and `BIC` when several fits are given.
#'   `likelihood` is `""` for a model without random effects and smooths, which has only one likelihood.
#' @references
#' Schwarz, G. (1978). Estimating the dimension of a model. *The Annals of Statistics*, 6(2), 461--464.
#'   \doi{10.1214/aos/1176344136}
#'
#' Delattre, M., Lavielle, M. and Poursat, M.-A. (2014). A note on BIC in mixed-effects models. *Electronic Journal of
#'   Statistics*, 8(1), 456--475. \doi{10.1214/14-ejs890}
#'
#' Hodges, J. S. and Sargent, D. J. (2001). Counting degrees of freedom in hierarchical and other richly-parameterised
#'   models. *Biometrika*, 88(2), 367--379. \doi{10.1093/biomet/88.2.367}
#'
#' Wood, S. N., Pya, N. and Säfken, B. (2016). Smoothing parameter and model selection for general smooth models.
#'   *Journal of the American Statistical Association*, 111(516), 1548--1563. \doi{10.1080/01621459.2016.1180986}
#' @seealso \code{\link{AIC.laplace_fit}}, \code{\link{logLik.laplace_fit}}, \code{\link{anova.laplace_fit}},
#'   \code{\link{bic}}, \code{\link{reml}}
#' @examples
#' \dontrun{
#' m <- laplace_model(
#'   response = weight,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 1 + Time + random(1 | Chick))
#' )
#' f1 <- laplace(model = m, data = ChickWeight)
#' m2 <- update(object = m, formula = list(mu ~ 1 + Time))
#' f2 <- laplace(model = m2, data = ChickWeight)
#' BIC(object = f1)
#' BIC(object = f1, f2, observations = nrow(ChickWeight))
#' }
#' @name BIC.laplace_fit
S7::method(BIC, fit_class) <- function(object, ..., marginal = TRUE, observations = NULL) {
  where <- "`BIC()`"
  if (!is.null(observations)) observations <- check_number(observations, "observations", where, lower = 0, closed = FALSE)
  criterion_of_fits(
    list(object, ...), c(deparse1(substitute(object)), dots_text(substitute(list(...)))), "BIC", where,
    function(f) likelihood_row(f, marginal, corrected = FALSE, where),
    function(f, row) log(if (is.null(observations)) row$observations else observations)
  )
}

dots_text <- function(call) vapply(as.list(call)[-1L], deparse1, "")

# The log-likelihood of a fit, which one it is, its degrees of freedom, and the number of observations.
likelihood_row <- function(f, marginal, corrected, where) {
  marginal <- check_flag(marginal, "marginal", where)
  t <- ask_fit(f, "information_criteria", where = where)$information_criteria
  only_one <- !("marginal_aic" %in% t$criterion)
  marginal <- marginal && !only_one
  kind <- if (marginal) "marginal" else "conditional"
  at <- match(paste0(kind, if (corrected && !marginal) "_aic_corrected" else "_aic"), t$criterion)
  bic <- t[match(paste0(kind, "_bic"), t$criterion), ]
  restricted <- marginal && identical(f@options$outer_criterion@name, "reml")
  list(
    log_likelihood = t$log_likelihood[at], df = t$degrees_of_freedom[at],
    likelihood = if (restricted) "restricted" else kind, only_one = only_one,
    observations = exp((bic$value + 2 * bic$log_likelihood) / bic$degrees_of_freedom)
  )
}

check_fits <- function(fits, names, where) {
  for (i in seq_along(fits)) {
    if (!S7::S7_inherits(fits[[i]], fit_class)) {
      stop_laplace("invalid_value", paste0("`", names[i], "` is not a model fitted by `laplace()`."), where = where)
    }
  }
}

criterion_of_fits <- function(fits, names, column, where, row_of, price_of) {
  check_fits(fits, names, where)
  rows <- lapply(fits, row_of)
  value <- vapply(seq_along(fits), function(i) {
    price_of(fits[[i]], rows[[i]]) * rows[[i]]$df - 2 * rows[[i]]$log_likelihood
  }, 0)
  if (length(fits) == 1L) {
    return(value)
  }
  check_comparable(fits, names, rows, where)
  out <- data.frame(
    likelihood = vapply(rows, function(r) if (r$only_one) "" else r$likelihood, ""), df = vapply(rows, function(r) r$df, 0), value = value,
    row.names = make.unique(names)
  )
  names(out)[3L] <- column
  out
}

check_comparable <- function(fits, names, rows, where) {
  refuse <- function(i, what, remedy = NULL) {
    stop_laplace(
      "not_applicable", paste0("`", names[1L], "` and `", names[i], "` cannot be compared: ", what, "."), remedy, where
    )
  }
  kinds <- vapply(rows, function(r) r$likelihood, "")
  # a fit with nothing to integrate has one likelihood, comparable with the marginal one of another
  if (length(i <- which((kinds == "restricted") != (kinds[1L] == "restricted"))) > 0L) {
    refuse(i[1L], "one likelihood is restricted, by `reml()`, and the other is not", "Fit both with `ml()`.")
  }
  # a model with one likelihood has no integral
  marginal <- which(kinds == "marginal" & !vapply(rows, function(r) r$only_one, TRUE))
  by_points <- vapply(fits[marginal], function(f) has_points(f@options$outer_criterion), TRUE)
  if (any(by_points) && !all(by_points)) {
    stop_laplace(
      "not_applicable", paste0(
        "`", names[marginal[by_points]][1L], "` and `", names[marginal[!by_points]][1L],
        "` cannot be compared: one integrates the random effects with `adaptive_quadrature()` and the other with `laplace_approximation()`."
      ), "Fit both with `outer_criterion = ml(integral = adaptive_quadrature())`.", where
    )
  }
  for (i in marginal[by_points]) {
    if ("too_few_points" %in% convergence(fits[[i]])@events$name) {
      stop_laplace(
        "not_applicable", paste0("`", names[i], "` cannot be compared: its points are too few for the log-likelihood."),
        "Fit it again with more `points` in `adaptive_quadrature()`.", where
      )
    }
  }
  first <- response_of(fits[[1L]])
  for (i in seq_along(fits)[-1L]) {
    if (!identical(response_of(fits[[i]]), first)) refuse(i, "their responses are not the same")
    if (kinds[1L] == "restricted" && !setequal(free_names(fits[[i]]), free_names(fits[[1L]]))) {
      refuse(i, "after `reml()` they have different coefficients without a penalty", "Fit both with `ml()`.")
    }
    if (kinds[1L] == "restricted" && !setequal(free_lines(fits[[i]]), free_lines(fits[[1L]]))) {
      refuse(i, "after `reml()` they have different smooths, or smooths with a different basis", "Fit both with `ml()`.")
    }
  }
}

response_of <- function(f) {
  d <- f@data
  list(d$rows, unname(d$columns[setdiff(names(d$columns), names(d$learned$recipes))]))
}

free_names <- function(f) {
  rows <- coefficient_rows(f)
  rows$name[!nzchar(rows$owner) & rows$state != "left_out" & !rows$of_hyper]
}

# The smooths that leave more than a constant without a penalty, each with its basis. The restricted likelihood has the
# determinant of those columns, which changes with the basis: 0.47 between 10 and 40 functions on one example.
free_lines <- function(f) {
  out <- character(0)
  walk_model(f@data$model, function(eq, paths) eq, function(tm, paths) {
    v <- tm@values
    if (tm@kind %in% c("s", "te")) {
      constant <- vapply(v$smooths, function(s) s@name %in% c("cyclic_smooth", "fourier_smooth") || (s@values$diff %||% s@values$order) == 1, TRUE)
      if (!all(constant) || !is.null(v$by)) {
        equation <- substr(paths[1L], 1L, nchar(paths[1L]) - nchar(tm@label))
        out <<- c(out, paste(c(equation, v$variables, v$by, vapply(v$smooths, call_text, "")), collapse = ", "))
      }
    }
    tm
  }, function(b, paths) b)
  out
}

# ---------------------------------------------------------------- the effects

#' Random effects of groups
#'
#' Returns a table of the estimated random effects for every \code{\link{random}} term in a model fitted by
#' \code{\link{laplace}}.
#'
#' The standard errors are the square roots of the diagonal entries of the covariance matrix of
#' \code{\link{full_covariance}}, so they include the uncertainty of the estimated hyperparameters (smoothing parameters,
#' standard deviations of random effects, and other penalty parameters) and any unpenalized
#' coefficients estimated by \code{\link{ml}} together with the hyperparameters.
#' For example, `random(1 + x | id)` in the equation of `mu` produces, for level `a`, one row with column `(Intercept)`
#' and one row with column `x`.
#' The estimate is the effect added to the equation.
#' When the equation has a \code{\link{log_link}}, `exp(estimate)` is the factor that multiplies the parameter.
#'
#' @param object A model fitted by \code{\link{laplace}}. Models without a `random()` term are refused.
#'
#' @return A data frame with columns `grouping`, `level`, `parameter`, `column`, `estimate`, `se`, and `state`.
#'   The `state` column takes `"estimated"`, `"held"`, `"at_kink"` (when a sparse penalty sets the effect to 0),
#'   `"boundary"`, `"left_out"`, `"to_plus_infinity"`, or `"to_minus_infinity"`, which are explained in
#'   \code{\link{summary.laplace_fit}}.
#' @seealso \code{\link{coef.laplace_fit}}, \code{\link{vcov.laplace_fit}}, \code{\link{random_effects_plot}},
#'   \code{\link{predict.laplace_fit}}, \code{\link{laplace}}
#' @examples
#' \dontrun{
#' m <- laplace_model(
#'   response = weight,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 1 + Time + random(1 | Chick))
#' )
#' f <- laplace(model = m, data = ChickWeight)
#' random_effects(object = f)
#' }
#' @export
random_effects <- function(object) {
  exact_arguments("random_effects")
  where <- "`random_effects()`"
  check_required(missing(object), "object", where)
  check_object(object, fit_class, "object", where, "laplace()")
  rows <- coefficient_rows(object)
  levels_of <- grouping <- parameter <- list()
  walk_model(object@data$model, function(eq, paths) eq, function(tm, paths) {
    if (tm@kind == "random") {
      levels_of[[paths[1L]]] <<- levels(object@data$columns[[tm@values$grouping]])
      grouping[[paths[1L]]] <<- tm@values$grouping
      parameter[[paths[1L]]] <<- substr(paths[1L], 1L, nchar(paths[1L]) - nchar(tm@label) - 1L)
    }
    tm
  }, function(b, paths) b)
  rows <- rows[rows$owner %in% names(levels_of), ]
  if (nrow(rows) == 0L) {
    stop_laplace("not_applicable", "the model has no `random()` term.", where = where)
  }
  # `x[a]`: the longest level that the name ends with
  rest <- substring(rows$name, nchar(rows$owner) + 2L)
  level <- character(nrow(rows))
  for (owner in names(levels_of)) {
    for (l in levels_of[[owner]][order(nchar(levels_of[[owner]]))]) {
      level[rows$owner == owner & endsWith(rest, paste0("[", l, "]"))] <- l
    }
  }
  data.frame(
    grouping = unlist(grouping[rows$owner]), level = level, parameter = unlist(parameter[rows$owner]),
    column = substr(rest, 1L, nchar(rest) - nchar(level) - 2L), estimate = rows$estimate, se = rows$se, state = rows$state,
    row.names = NULL
  )
}

# ---------------------------------------------------------------- predictions

#' Select model parameters for prediction
#'
#' Builds a quantity specification that requests parameter values in `what` of \code{\link{predict.laplace_fit}} and
#' \code{\link{fitted.laplace_fit}}, or in `parameters` of \code{\link{prediction_plot}}.
#'
#' @param names A character vector of parameter names, such as `"mu"`, or `NULL`. The default is `NULL`, which selects
#'   all modeled parameters. In a model with hidden states these are the parameters of the states:
#'   \code{\link{transition_probabilities}} gives the transition probabilities.
#' @param link_scale If `TRUE`, returns values on the equation scale before applying the inverse of the link function. If
#'   `FALSE` (the default), returns values on the natural parameter scale.
#'
#' @return A `laplace_quantity` specification.
#' @seealso \code{\link{predict.laplace_fit}}, \code{\link{fitted.laplace_fit}}, \code{\link{category_values}},
#'   \code{\link{correlation_values}}, \code{\link{prediction_plot}}
#' @examples
#' parameter_values(names = "mu", link_scale = TRUE)
#' @export
parameter_values <- function(names = NULL, link_scale = FALSE) {
  exact_arguments("parameter_values")
  where <- "`parameter_values()`"
  if (!is.null(names) && (!is.character(names) || length(names) == 0L || anyNA(names))) {
    stop_laplace("invalid_value", paste0(where, ": `names` must be names of parameters, such as `\"mu\"`."), argument = "names")
  }
  quantity_class(name = "parameter_values", values = list(names = names, link_scale = check_flag(link_scale, "link_scale", where)))
}

#' Predict with estimated random effects
#'
#' Builds an effects specification that evaluates predictions at the estimated random effects of the groups in `effects` of
#' \code{\link{predict.laplace_fit}}.
#'
#' Predictions are conditional on the estimated random effects of each grouping level (Zeger, Liang and Albert, 1988;
#' Skrondal and Rabe-Hesketh, 2009).
#'
#' @param new_levels If `TRUE`, grouping levels absent from the fit receive random effect `0`. If `FALSE` (the default),
#'   unseen grouping levels are refused.
#'
#' @return A `laplace_effects` specification.
#' @references
#' Zeger, S. L., Liang, K.-Y. and Albert, P. S. (1988). Models for longitudinal data: a generalized estimating equation
#'   approach. *Biometrics*, 44(4), 1049--1060. \doi{10.2307/2531734}
#'
#' Skrondal, A. and Rabe-Hesketh, S. (2009). Prediction in multilevel generalized linear models. *Journal of the Royal
#'   Statistical Society Series A: Statistics in Society*, 172(3), 659--687. \doi{10.1111/j.1467-985x.2009.00587.x}
#' @seealso \code{\link{predict.laplace_fit}}, \code{\link{zero_effects}}, \code{\link{averaged_effects}},
#'   \code{\link{random_effects}}
#' @examples
#' estimated_effects(new_levels = TRUE)
#' @export
estimated_effects <- function(new_levels = FALSE) {
  exact_arguments("estimated_effects")
  effects_class(
    name = "estimated_effects", values = list(new_levels = check_flag(new_levels, "new_levels", "`estimated_effects()`"))
  )
}

#' Predict with random effects set to zero
#'
#' Builds an effects specification that sets all group random effects to `0` in `effects` of
#' \code{\link{predict.laplace_fit}}.
#'
#' Setting random effects to `0` gives predictions for a group at the centre of the distribution of the random
#' effects,
#' which differ from population-averaged predictions when the link function is nonlinear (Zeger, Liang and Albert, 1988;
#' Skrondal and Rabe-Hesketh, 2009).
#' An effect that is always positive, such as one with \code{\link{gamma1_distrib}}, is set to its mean, and one whose
#' exponential has such a distrib to the logarithm of that mean.
#' With `zero_effects()`, `newdata` in \code{\link{predict.laplace_fit}} does not need grouping columns unless another part
#' of the model reads them.
#'
#' @return A `laplace_effects` specification.
#' @references
#' Zeger, S. L., Liang, K.-Y. and Albert, P. S. (1988). Models for longitudinal data: a generalized estimating equation
#'   approach. *Biometrics*, 44(4), 1049--1060. \doi{10.2307/2531734}
#'
#' Skrondal, A. and Rabe-Hesketh, S. (2009). Prediction in multilevel generalized linear models. *Journal of the Royal
#'   Statistical Society Series A: Statistics in Society*, 172(3), 659--687. \doi{10.1111/j.1467-985x.2009.00587.x}
#' @seealso \code{\link{predict.laplace_fit}}, \code{\link{estimated_effects}}, \code{\link{averaged_effects}},
#'   \code{\link{random_effects}}
#' @examples
#' zero_effects()
#' @export
zero_effects <- function() {
  exact_arguments("zero_effects")
  effects_class(name = "zero_effects", values = list())
}

#' Predict by averaging over random effects
#'
#' Builds an effects specification that averages each predicted quantity over the estimated distribution of the group
#' random effects in `effects` of \code{\link{predict.laplace_fit}}.
#'
#' The population-averaged mean of a parameter such as `mu` over the groups differs from its value at zero random effects
#' unless the link function is the identity (Zeger, Liang and Albert, 1988; Skrondal and Rabe-Hesketh, 2009).
#' When the average is computed by simulation, \code{\link{predict.laplace_fit}} appends a `.simulation_error` column.
#' With \code{\link{moment_values}} and \code{\link{quantile_values}}, the variance, the standard deviation, and the
#' quantiles are those of the response of a group taken at random.
#' They are computed from 4000 simulated responses for each row, using a seed from R's random number generator.
#' Each such column is followed by its Monte Carlo standard error, such as `quantile(0.95).simulation_error`.
#'
#' An average can be infinite or not exist when the random effects are not normal.
#' For example, let \eqn{\eta} be the value of the equation.
#' With a log link and random effects with a Student t or a Cauchy distrib, the average of \eqn{\exp(\eta)} is infinite.
#' The column is then `Inf`, `-Inf`, or `NaN`, and \code{\link{predict.laplace_fit}} gives a warning.
#' A finite average whose `.simulation_error` is `Inf` changes much from one seed to another.
#' Quantiles are always finite.
#'
#' With `averaged_effects()`, `newdata` in \code{\link{predict.laplace_fit}} does not need grouping columns unless another
#' part of the model reads them.
#'
#' @return A `laplace_effects` specification.
#' @references
#' Zeger, S. L., Liang, K.-Y. and Albert, P. S. (1988). Models for longitudinal data: a generalized estimating equation
#'   approach. *Biometrics*, 44(4), 1049--1060. \doi{10.2307/2531734}
#'
#' Skrondal, A. and Rabe-Hesketh, S. (2009). Prediction in multilevel generalized linear models. *Journal of the Royal
#'   Statistical Society Series A: Statistics in Society*, 172(3), 659--687. \doi{10.1111/j.1467-985x.2009.00587.x}
#' @seealso \code{\link{predict.laplace_fit}}, \code{\link{estimated_effects}}, \code{\link{zero_effects}},
#'   \code{\link{random_effects}}
#' @examples
#' averaged_effects()
#' @export
averaged_effects <- function() {
  exact_arguments("averaged_effects")
  effects_class(name = "averaged_effects", values = list())
}

#' Select category probabilities for prediction
#'
#' Builds a quantity specification that requests the probability of every category of an ordinal or multinomial response in
#' `what` of \code{\link{predict.laplace_fit}} and \code{\link{fitted.laplace_fit}}.
#'
#' @return A `laplace_quantity` specification.
#' @seealso \code{\link{predict.laplace_fit}}, \code{\link{fitted.laplace_fit}}, \code{\link{parameter_values}},
#'   \code{\link{ordinal_distrib}}, \code{\link{multinomial_distrib}}
#' @examples
#' category_values()
#' @export
category_values <- function() {
  exact_arguments("category_values")
  quantity_class(name = "category_values", values = list())
}

#' Select response correlations for prediction
#'
#' Builds a quantity specification that requests the correlations between responses of a multi-response model in `what` of
#' \code{\link{predict.laplace_fit}} and \code{\link{fitted.laplace_fit}}.
#'
#' For a Student t distrib, these are the correlations of the scale matrix.
#' For a copula, these are the correlations of the latent scores.
#'
#' @return A `laplace_quantity` specification.
#' @seealso \code{\link{predict.laplace_fit}}, \code{\link{fitted.laplace_fit}}, \code{\link{parameter_values}},
#'   \code{\link{gaussian_copula}}, \code{\link{student_t_copula}}
#' @examples
#' correlation_values()
#' @export
correlation_values <- function() {
  exact_arguments("correlation_values")
  quantity_class(name = "correlation_values", values = list())
}

#' Confidence interval for predicted quantities
#'
#' Builds a Wald confidence interval specification for `interval` of \code{\link{predict.laplace_fit}}.
#' For the interval of a new response, use \code{\link{prediction_interval}}.
#'
#' For a quantity with link \eqn{g}, the interval is
#' \deqn{g^{-1}\bigl(\hat{\eta} \pm z_{(1 + \mathrm{level})/2}\,\mathrm{se}(\hat{\eta})\bigr),}
#' where \eqn{z_p} is the \eqn{p}-quantile of the standard normal distribution and \eqn{\hat{\eta} = g(\hat{\theta})}.
#' Category probabilities, mixture weights, and `mu[k]` of multinomial and Dirichlet models use
#' the logit scale; correlations use the rhobit (inverse hyperbolic tangent) scale.
#' The variance and the standard deviation of the response use the log scale. The mean and the quantiles use the logit
#' scale when the response lies between 0 and 1, the log scale when it cannot be negative, and their own scale otherwise.
#' A quantile of a discrete response has no interval, because it changes by jumps when the parameters change: its columns
#' are `NaN`, and a warning says so.
#' When \eqn{\mathrm{se}(\hat{\eta})} is not available directly (for example under \code{\link{averaged_effects}}), it is
#' approximated by the delta method using a central finite-difference derivative of \eqn{g^{-1}}.
#' Standard errors come from \code{\link{full_covariance}} or \code{\link{conditional_covariance}} (Kass and Steffey, 1989;
#' Wood, Pya and Säfken, 2016).
#' With \code{\link{averaged_effects}}, standard errors treat estimated hyperparameters and unpenalized coefficients
#' estimated by \code{\link{ml}} together with the hyperparameters as fixed, regardless of `covariance`.
#'
#' @param level A finite number strictly between `0` and `1` for the confidence level. The default is `0.95`.
#' @param covariance An object from \code{\link{full_covariance}} or \code{\link{conditional_covariance}}. The default is
#'   `full_covariance()`.
#'
#' @return A `laplace_interval` specification.
#' @references
#' Kass, R. E. and Steffey, D. (1989). Approximate Bayesian inference in conditionally independent hierarchical models
#'   (parametric empirical Bayes models). *Journal of the American Statistical Association*, 84(407), 717--726.
#'   \doi{10.1080/01621459.1989.10478825}
#'
#' Wood, S. N., Pya, N. and Säfken, B. (2016). Smoothing parameter and model selection for general smooth models.
#'   *Journal of the American Statistical Association*, 111(516), 1548--1563. \doi{10.1080/01621459.2016.1180986}
#' @seealso \code{\link{predict.laplace_fit}}, \code{\link{full_covariance}}, \code{\link{conditional_covariance}},
#'   \code{\link{averaged_effects}}
#' @examples
#' confidence_interval(level = 0.9)
#' confidence_interval(level = 0.95, covariance = conditional_covariance())
#' @export
confidence_interval <- function(level = 0.95, covariance = full_covariance()) {
  exact_arguments("confidence_interval")
  where <- "`confidence_interval()`"
  level <- check_number(level, "level", where, lower = 0, upper = 1, closed = FALSE)
  check_object(covariance, covariance_class, "covariance", where, "conditional_covariance()")
  interval_class(name = "confidence_interval", values = list(level = level, covariance = covariance))
}

#' Predict distrib parameters and quantities for new or fitted rows
#'
#' Returns predicted quantities of the response distrib for each row of `newdata` or for the rows of a model fitted by
#' \code{\link{laplace}}.
#'
#' Predictions use either conditional random effects via \code{\link{estimated_effects}}, zero random effects via
#' \code{\link{zero_effects}}, or population-averaged expectations over the Gaussian random-effects distribution via
#' \code{\link{averaged_effects}} (Zeger, Liang and Albert, 1988; Skrondal and Rabe-Hesketh, 2009).
#' When `newdata` is given, it must contain every explanatory variable that the model reads; the response is not needed,
#' and grouping columns are not needed with \code{\link{zero_effects}} or \code{\link{averaged_effects}} unless another
#' term reads them.
#' Beyond the range of the fit data, B-splines and Legendre polynomials extrapolate linearly and periodic bases repeat.
#' New levels of a factor in a linear term are refused, as is `newdata` for models with a score-driven recursion or
#' hidden states.
#' In a cumulative ordinal model, rows where predicted thresholds cross receive `NA` category probabilities.
#' Any row that depends on a coefficient that the fit left out receives `NA` and triggers a warning of class
#' `laplace_warning_left_out`.
#'
#' @section Usage:
#' ```r
#' predict(
#'   object,
#'   newdata = NULL,
#'   ...,
#'   what = parameter_values(),
#'   effects = estimated_effects(),
#'   interval = NULL
#' )
#' ```
#'
#' @param object A model fitted by \code{\link{laplace}}.
#' @param newdata A data frame, a named list of columns with the same number of rows, or `NULL`. If `NULL` (the default),
#'   uses the rows of the fit. Missing values are refused. `NULL` is refused when the fit used
#'   `laplace_control(keep_data = FALSE)` and either `interval` is supplied or `effects` is \code{\link{zero_effects}} or
#'   \code{\link{averaged_effects}}.
#' @param ... Additional arguments, which are not used. An argument here is an error.
#' @param what An object from \code{\link{parameter_values}}, \code{\link{category_values}},
#'   \code{\link{correlation_values}}, \code{\link{moment_values}}, or \code{\link{quantile_values}}, or a list of them.
#'   The default is `parameter_values()`.
#' @param effects An object from \code{\link{estimated_effects}}, \code{\link{zero_effects}}, or
#'   \code{\link{averaged_effects}}. The default is `estimated_effects()`.
#' @param interval An object from \code{\link{confidence_interval}} or \code{\link{prediction_interval}}, a list with one
#'   of each, or `NULL`. If `NULL` (the default), omits standard errors and intervals. With
#'   \code{\link{averaged_effects}}, the variance, the standard deviation, and the quantiles have no confidence interval,
#'   and asking for one is an error.
#'
#' @return A data frame with one row per input row and one column per requested quantity, such as `mu`, `link(mu)` on the
#'   equation scale, `probability[mild]` for a category, `cor[a, b]`, `mean`, `variance`, or `quantile(0.95)`.
#'   With \code{\link{prediction_interval}}, the last columns are `response.lower` and `response.upper`.
#'   With \code{\link{confidence_interval}}, each column is followed by its standard error and interval endpoints (`mu.se`,
#'   `mu.lower`, `mu.upper`). With \code{\link{averaged_effects}}, a quantity whose average is computed by simulation is
#'   followed by its Monte Carlo standard error (`mu.simulation_error`, `quantile(0.95).simulation_error`).
#' @references
#' Zeger, S. L., Liang, K.-Y. and Albert, P. S. (1988). Models for longitudinal data: a generalized estimating equation
#'   approach. *Biometrics*, 44(4), 1049--1060. \doi{10.2307/2531734}
#'
#' Skrondal, A. and Rabe-Hesketh, S. (2009). Prediction in multilevel generalized linear models. *Journal of the Royal
#'   Statistical Society Series A: Statistics in Society*, 172(3), 659--687. \doi{10.1111/j.1467-985x.2009.00587.x}
#' @seealso \code{\link{fitted.laplace_fit}}, \code{\link{parameter_values}}, \code{\link{estimated_effects}},
#'   \code{\link{confidence_interval}}, \code{\link{prediction_plot}}, \code{\link{moment_values}},
#'   \code{\link{quantile_values}}
#' @examples
#' \dontrun{
#' m <- laplace_model(
#'   response = weight,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 1 + Time + random(1 | Chick))
#' )
#' f <- laplace(model = m, data = ChickWeight)
#' predict(object = f, interval = confidence_interval())
#' predict(
#'   object = f,
#'   newdata = data.frame(Time = c(0, 5)),
#'   effects = zero_effects()
#' )
#' }
#' @importFrom stats predict fitted
#' @name predict.laplace_fit
S7::method(predict, fit_class) <- function(object, newdata = NULL, ..., what = parameter_values(),
                                           effects = estimated_effects(), interval = NULL) {
  where <- "`predict()`"
  refuse_dots("predict()", ...)
  what <- check_what(what, where)
  check_object(effects, effects_class, "effects", where, "zero_effects()")
  intervals <- check_intervals(interval, effects, object, where)
  interval <- intervals$confidence_interval
  new_response <- intervals$prediction_interval
  estimated <- effects@name == "estimated_effects"
  if (effects@name == "simulated_effects") {
    stop_laplace(
      "invalid_value", "`simulated_effects()` is for `simulate()`.", "Here use `averaged_effects()` for a group taken at random.",
      where, "effects"
    )
  }
  if (!is.null(interval) && effects@name == "averaged_effects" && any(vapply(what, needs_draws, TRUE))) {
    stop_laplace(
      "not_available", "with `averaged_effects()` the variance, the standard deviation and the quantiles have no confidence interval.",
      "Leave out `interval`, or ask for the mean and the parameters alone.", where, "interval"
    )
  }
  if (is.null(newdata) && estimated && length(intervals) == 0L) {
    return(fitted_rows(object, what, where))
  }
  asked <- rows_to_predict(object, newdata, where, any_group = !estimated)
  made <- asked$made
  by_draws <- list()
  if (effects@name == "averaged_effects") {
    # the library averages parameters and means; a quantile, or a variance, is not a mean over the groups
    drawn <- vapply(what, needs_draws, TRUE)
    by_draws <- do.call(c, lapply(what[drawn], function(w) averaged_columns(object, made, w, where)))
  }
  table <- ask_fit(
    object, "prediction", quantities = c(library_quantities(what, object, interval, averaged = effects@name == "averaged_effects"), predictive_quantiles(new_response)),
    effects = switch(effects@name, estimated_effects = "conditional", zero_effects = "at_zero", averaged_effects = "averaged_over_law"),
    new_levels = if (!estimated || effects@values$new_levels) "at_zero" else "refuse",
    standard_errors = if (!is.null(interval)) TRUE,
    link_covariances = if (!is.null(interval) && effects@name != "averaged_effects" && length(matrix_entry_names(object)) > 0L) TRUE,
    covariance = if (!is.null(interval) && estimated_errors(interval, effects)) "conditional",
    data = made, where = where
  )$prediction
  if (length(by_draws) > 0L) by_draws <- without_moments(by_draws, table)
  out <- parameter_columns(c(table, by_draws), what, object, where, interval, averaged = effects@name == "averaged_effects")
  if (!is.null(new_response)) out <- cbind(out, prediction_columns(table, where))
  out <- left_out_rows(out, made$undetermined, object, where)
  if (is.character(asked$row_names)) rownames(out) <- asked$row_names
  out
}

# `NA` where a row needs a coefficient that the fit left out: the parameter that reads it, and all that is of the response.
left_out_rows <- function(out, undetermined, object, where) {
  of_response <- grepl("^(mean|variance|standard_deviation|quantile|response|sim_[0-9]+)\\b", names(out))
  for (path in names(undetermined)) {
    rows <- undetermined[[path]]
    if (any(rows)) {
      parameter <- parameter_of_path(path, object)
      of_parameter <- sub("^link\\((.*)\\)$", "\\1", sub("\\.(se|lower|upper|simulation_error)$", "", names(out)))
      if (object@data$model@distrib@name %in% c("ordinal", "multinomial")) {
        of_parameter[startsWith(of_parameter, "probability[")] <- parameter
      }
      if (object@data$model@distrib@name == "ordinal") of_parameter <- without_index(of_parameter)
      out[rows, of_parameter == parameter | of_response] <- NA_real_
      warning(warningCondition(
        paste0(where, ": ", counted(sum(rows), "row"), " of `newdata` ", if (sum(rows) == 1L) "is" else "are", " `NA` in `",
               parameter, "`, because they need a coefficient that the fit left out."),
        class = c("laplace_warning_left_out", "laplace_warning"), call = NULL
      ))
    }
  }
  out
}

# The rows of a prediction: those of `newdata`, or those of the fit.
rows_to_predict <- function(object, newdata, where, any_group = FALSE) {
  row_names <- NULL
  if (is.null(newdata)) {
    if (isTRUE(object@data$without_rows)) {
      stop_laplace(
        "not_applicable", "the fitted model was made with `keep_data = FALSE` and does not have the data.", "Give them as `newdata`.",
        where, "newdata"
      )
    }
    made <- c(object@data[c("columns", "matrices", "rows")], list(undetermined = list()))
    made$columns <- made$columns[names(object@data$learned$recipes)]
  } else {
    if (any_group) newdata <- with_any_group(newdata, object@data$learned)
    made <- new_rows(object@data$learned, newdata, where)
    made$matrices <- object@data$matrices
    row_names <- if (is.data.frame(newdata)) attr(newdata, "row.names")
  }
  # the number of trials of each row is the sum of its counts
  if (object@data$model@distrib@name == "multinomial") {
    counts <- unlist(response_roles(object@data$model@response), use.names = FALSE)
    if (is.null(newdata)) {
      made$columns[["(size)"]] <- object@data$columns[["(size)"]]
    } else if (all(counts %in% names(newdata))) {
      made$columns[["(size)"]] <- Reduce(`+`, lapply(counts, function(name) as.double(newdata[[name]])))
    }
  }
  # the library counts the rows on a column, and a model without variables has none
  if (length(made$columns) == 0L) made$columns <- list(row = double(made$rows))
  list(made = made, row_names = row_names)
}

#' Fitted distrib parameters for the fit rows
#'
#' Returns the requested quantities of the response distrib evaluated at each row of the data passed to
#' \code{\link{laplace}}, in the original row order.
#'
#' @section Usage:
#' ```r
#' fitted(object, ..., what = parameter_values())
#' ```
#'
#' @param object A model fitted by \code{\link{laplace}}.
#' @param ... Additional arguments, which are not used. An argument here is an error.
#' @param what An object from \code{\link{parameter_values}}, \code{\link{category_values}},
#'   \code{\link{correlation_values}}, \code{\link{moment_values}}, or \code{\link{quantile_values}}, or a list of them.
#'   The default is `parameter_values()`.
#'
#' @return A data frame with one row for each row of the fit data and one column for each requested quantity, such as `mu`,
#'   `link(mu)` on the equation scale, `probability[mild]` for a category, `cor[a, b]`, `mean`, `variance`, or
#'   `quantile(0.95)`.
#' @seealso \code{\link{predict.laplace_fit}}, \code{\link{parameter_values}}, \code{\link{category_values}},
#'   \code{\link{correlation_values}}, \code{\link{laplace}}, \code{\link{moment_values}}, \code{\link{quantile_values}}
#' @examples
#' \dontrun{
#' m <- laplace_model(
#'   response = weight,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 1 + Time + random(1 | Chick))
#' )
#' f <- laplace(model = m, data = ChickWeight)
#' fitted(object = f)
#' fitted(object = f, what = parameter_values(names = "mu", link_scale = TRUE))
#' }
#' @name fitted.laplace_fit
S7::method(fitted, fit_class) <- function(object, ..., what = parameter_values()) {
  refuse_dots("fitted()", ...)
  fitted_rows(object, check_what(what, "`fitted()`"), "`fitted()`")
}

fitted_rows <- function(f, what, where) {
  table <- ask_fit(f, "fitted_values", quantities = library_quantities(what, f), where = where)$fitted_values
  parameter_columns(table, what, f, where)
}

# New rows whose effects are zero, or averaged, need no group: one that is not given is the first of the fit.
with_any_group <- function(newdata, learned) {
  is_group <- vapply(learned$recipes, function(r) identical(r$closed, FALSE), TRUE)
  groups <- unlist(lapply(learned$recipes[is_group], function(r) r$variables))
  read <- c(
    unlist(lapply(learned$recipes[!is_group], function(r) r$variables)), unlist(lapply(learned$formulas, function(f) all.vars(f$formula)))
  )
  for (nm in setdiff(groups, c(names(newdata), read))) {
    newdata[[nm]] <- rep(learned$variables[[nm]]$levels[1L], if (length(newdata) > 0L) NROW(newdata[[1L]]) else 0L)
  }
  newdata
}

check_what <- function(what, where) {
  if (!is.list(what) || S7::S7_inherits(what)) what <- list(what)
  for (w in what) check_object(w, quantity_class, "what", where, "parameter_values()")
  what
}

# The correlations of three responses or more, which the library estimates through other numbers.
response_pairs <- function(f) {
  table <- f@data$model@parameters
  known <- names(table)[without_index(names(table)) == "cor"]
  if ((length(known) > 1L || any(vapply(table[known], on_cholesky_scale, TRUE))) && is.null(components_of(f@data$model@distrib))) known
}

# The entries of a free covariance or precision matrix of the responses, by component of the distrib: the library has the
# numbers of the Cholesky factor in their place.
matrix_entry_names <- function(f) {
  table <- f@data$model@parameters
  table <- table[vapply(table, function(p) p$base %in% c("covariance", "precision") && on_cholesky_scale(p), TRUE)]
  if (is.null(components_of(f@data$model@distrib))) return(if (length(table) > 0L) list(names(table)))
  split(names(table), vapply(table, function(p) p$indices[[length(p$indices)]][1L], ""))
}

# The table with a column `entry(name)` for each of them, and its standard error.
# ponytail: with the mean over the groups the library has no covariances of the numbers, so the entries have no standard error
with_entries <- function(table, f, in_library) {
  for (names in matrix_entry_names(f)) {
    own <- in_library[names]
    if (is.null(table[[own[1L]]])) next  # the parameters were not asked for
    covariance <- if (!is.null(table[[paste0(own[1L], ".standard_error")]])) {
      function(p, q) {
        if (p == q) return(table[[paste0(own[p], ".standard_error")]]^2)
        table[[sprintf("link_covariance(%s, %s)", own[min(p, q)], own[max(p, q)])]] %||% NA_real_
      }
    }
    entries <- cholesky_entries(unname(as.list(table[own])), covariance)
    for (k in seq_along(names)) {
      table[[sprintf("entry(%s)", names[k])]] <- entries[[k]]$value
      if (!is.null(covariance)) table[[sprintf("entry(%s).standard_error", names[k])]] <- entries[[k]]$se
    }
  }
  table
}

# With an interval, the ends of a parameter are those of its equation.
library_quantities <- function(what, f, interval = NULL, averaged = FALSE) {
  pairs <- response_pairs(f)
  unique(do.call(c, lapply(what, function(w) {
    as.list(switch(
      w@name,
      category_values = "category_probabilities", correlation_values = "correlations",
      moment_values = unique(c(if ("mean" %in% w@values$names || averaged) "mean", if (!averaged && any(w@values$names != "mean")) "variance")),
      quantile_values = if (averaged) "mean" else lapply(w@values$probabilities, function(p) list(kind = "quantile", probability = p)),
      if (w@values$link_scale) {
        "link_values"
      } else {
        c("parameters", if (!is.null(interval)) "link_values",
          if (length(pairs) > 0L && (is.null(w@values$names) || any(c("cor", pairs) %in% w@values$names))) "correlations")
      }
    ))
  })))
}

# Whether the standard errors take the numbers of the criterion as known.
estimated_errors <- function(interval, effects) {
  interval@values$covariance@name == "conditional_covariance" || effects@name == "averaged_effects"
}

# The columns asked for, in the order of `what`, with the names of R, each with its interval.
parameter_columns <- function(table, what, f, where, interval = NULL, averaged = FALSE) {
  known <- names(f@data$model@parameters)
  # the exponent of box_cox_response() is of the response, not of its law
  free <- vapply(f@data$model@parameters, function(p) is.null(p$held), TRUE)
  base <- vapply(f@data$model@parameters, function(p) p$base, "")
  # a held log ratio is not a held probability: that one changes with the other probabilities of its kind
  known <- known[(free | base %in% intersect(c("mass", "weight", "transition"), base[free])) & base != "exponent"]
  if (f@data$model@distrib@name == "hidden_markov") {
    # they belong to a move between two rows and to the first row of a series, not to a row
    of_states <- c("transition", "init")
    for (w in what) if (any(without_index(w@values$names) %in% of_states)) {
      stop_laplace(
        "invalid_value", "the probabilities of moving between hidden states, and of the first state, are not parameters of a row.",
        "Use `transition_probabilities()`, or `summary()` for the first state.", where, "names"
      )
    }
    known <- known[!without_index(known) %in% of_states]
  }
  if (f@data$model@distrib@name == "ordinal") {
    # one for each comparison
    known <- unique(sub("^link\\((.*)\\)$", "\\1", grep("^(link\\()?mu\\[[0-9]+\\]\\)?$", names(table), value = TRUE)))
    in_library <- stats::setNames(known, known)
  } else {
    in_library <- vapply(known, equation_in_library, "", book = f@names)
  }
  # the library has the square root of each precision of a diagonal matrix
  # ponytail: averaged over the groups this is the square of the mean of the roots, exact when no effect is on a precision
  for (nm in in_library[startsWith(in_library, "root_precision[")]) {
    error <- paste0(nm, ".standard_error")
    if (!is.null(table[[error]])) table[[error]] <- 2 * table[[nm]] * table[[error]]
    if (!is.null(table[[nm]])) table[[nm]] <- table[[nm]]^2
  }
  table <- with_entries(table, f, in_library)
  of_kind <- c(category_values = "^probability\\[", correlation_values = "^correlation\\(")
  picked <- unlist(lapply(what, function(w) {
    if (quantity_of_response(w)) {
      columns <- names(columns_of_response(table, w))
      return(columns[!endsWith(columns, ".standard_error")])
    }
    if (w@name %in% names(of_kind)) {
      columns <- setdiff(grep(of_kind[[w@name]], names(table), value = TRUE), grep("error$", names(table), value = TRUE))
      return(correlation_name(columns))
    }
    asked <- w@values$names
    for (nm in asked) {
      if (!any(nm == known | nm == without_index(known))) {
        near <- did_you_mean(nm, known)
        stop_laplace(
          "unknown_name", paste0("`", nm, "` is not a parameter of the model, which has ", quoted(known), "."),
          if (!is.null(near)) paste0("Did you mean `", near, "`?"), where, "names"
        )
      }
    }
    chosen <- if (is.null(asked)) known else known[known %in% asked | without_index(known) %in% asked]
    if (w@values$link_scale) paste0("link(", chosen, ")") else chosen
  }))
  picked <- unique(picked)
  own <- c(in_library, stats::setNames(sprintf("link(%s)", in_library), sprintf("link(%s)", known)))
  for (w in what) if (quantity_of_response(w)) table <- c(table, columns_of_response(table, w))
  entries <- unlist(matrix_entry_names(f))
  own[entries] <- sprintf("entry(%s)", entries)
  pairs <- grep("^correlation\\(.*\\)$", names(table), value = TRUE)
  own[correlation_name(pairs)] <- pairs
  lags <- grep("^cor\\[lag [0-9]+\\]$", known, value = TRUE)
  if (length(pairs) > 0L && length(lags) > 0L) {
    columns <- response_columns(f@data$model@response)
    own[lags] <- paste0("correlation(", columns[1L], ", ", columns[seq_along(lags) + 1L], ")")
  }
  others <- setdiff(picked, names(own))
  own[others] <- others
  at <- match(own[picked], names(table))
  if (anyNA(at)) no_name("the values of `", picked[is.na(at)][1L], "`, that are not in the answer")
  out <- as.data.frame(table[at], optional = TRUE)
  names(out) <- picked
  if (is.null(interval) && !averaged) {
    return(out)
  }
  parts <- lapply(picked, function(nm) {
    column <- own[[nm]]
    part <- c(
      out[nm],
      if (!is.null(interval)) stats::setNames(ends_of(table, nm, column, f@data$model, interval@values$level, averaged), paste0(nm, c(".se", ".lower", ".upper")))
    )
    part[[paste0(nm, ".simulation_error")]] <- table[[paste0(column, ".simulation_error")]]
    part
  })
  if (averaged) warn_infinite_averages(out, where)
  # the reason can be that of a prediction interval, which says so itself
  errors <- unlist(lapply(parts, function(part) part[endsWith(names(part), ".se")]), recursive = FALSE)
  lost <- nzchar(table$no_error_because) & Reduce(`|`, lapply(errors, is.na), FALSE)
  # these rows have the warning above
  if (averaged) lost <- lost & !Reduce(`|`, lapply(out, function(x) !is.finite(x)), FALSE)
  why <- unique(table$no_error_because[lost])
  if (!is.null(interval) && length(why) > 0L) {
    warning(warningCondition(
      paste0(where, ": no interval for ", counted(sum(lost), "row"), ": ", plain_words(why[1L]), "."),
      class = c("laplace_warning_no_interval", "laplace_warning"), call = NULL
    ))
  }
  as.data.frame(do.call(c, parts), optional = TRUE)
}

# The variances and the standard deviations of 4000 draws are finite also when those of the response are not: they are
# infinite when the square of the mean has no finite average, and do not exist when the mean itself has none.
# ponytail: a variance that is infinite through the dispersion alone is not seen; it needs the average of the variance
without_moments <- function(by_draws, table) {
  for (nm in grep("^(variance|standard_deviation)", names(by_draws), value = TRUE)) {
    part <- sub("^(variance|standard_deviation)(.*?)(\\.simulation_error)?$", "mean\\2", nm, perl = TRUE)
    of_error <- endsWith(nm, ".simulation_error")
    if (is.null(table[[part]])) next
    error <- table[[paste0(part, ".simulation_error")]]
    if (!is.null(error)) by_draws[[nm]][is.finite(table[[part]]) & error %in% Inf] <- if (of_error) NaN else Inf
    by_draws[[nm]][!is.finite(table[[part]])] <- NaN
  }
  by_draws
}

warn_infinite_averages <- function(out, where) {
  lost <- vapply(out, function(x) sum(!is.finite(x)), 1)
  lost <- lost[lost > 0]
  if (length(lost) == 0L) return(invisible())
  warning(warningCondition(
    paste0(
      where, ": the average over the random effects is infinite or does not exist for ",
      paste0("`", names(lost), "` (", vapply(lost, counted, "", "row"), ")", collapse = ", "), "."
    ),
    class = c("laplace_warning_infinite_average", "laplace_warning"), call = NULL
  ))
}

# `cor[a, b]` for `correlation(a, b)` of the library.
correlation_name <- function(column) sub("^correlation\\((.*)\\)$", "cor[\\1]", column)

# The standard error and the ends of the interval of one column.
ends_of <- function(table, name, column, m, level, averaged) {
  estimate <- table[[column]]
  error <- table[[paste0(column, ".standard_error")]]
  z <- stats::qnorm((1 + level) / 2)
  link <- if (!startsWith(name, "link(")) link_of_quantity(name, m)
  eta <- estimate
  eta_error <- error
  if (!is.null(link)) {
    at <- sprintf("link(%s)", column)
    # the equation of a category, or the mean over the groups, is on another scale than the logit of the probability
    same <- !averaged && at %in% names(table) && isTRUE(all.equal(link_inverse(link, table[[at]]), estimate, tolerance = 1e-6))
    if (same) {
      eta <- table[[at]]
      eta_error <- table[[paste0(at, ".standard_error")]]
    } else {
      eta <- link_value(link, estimate)
      step <- 1e-5 * (1 + abs(eta))
      eta_error <- error * 2 * step / abs(link_inverse(link, eta + step) - link_inverse(link, eta - step))
    }
  }
  back <- function(x) if (is.null(link)) x else link_inverse(link, x)
  ends <- list(back(eta - z * eta_error), back(eta + z * eta_error))
  list(error, pmin(ends[[1L]], ends[[2L]]), pmax(ends[[1L]], ends[[2L]]))
}

# The link on whose scale the interval of a quantity is made; NULL: that of the quantity itself.
link_of_quantity <- function(name, m) {
  law <- m@distrib@name
  if (grepl("^(mean|variance|standard_deviation|quantile)\\b", name)) return(link_of_response_quantity(name, m))
  if (startsWith(name, "cor[")) return(rhobit_link())
  if (startsWith(name, "probability[")) return(logit_link())
  if (law == "ordinal") return(m@distrib@values$ordlink@values$link)
  if (law %in% c("multinomial", "dirichlet") && startsWith(name, "mu[")) return(logit_link())
  if (grepl("^(weight|transition|mass)\\[", name)) return(logit_link())
  # an entry of a free matrix: the logarithm on its diagonal
  if (on_cholesky_scale(m@parameters[[name]])) {
    diagonal <- length(m@parameters[[name]]$indices) == 1L + !is.null(components_of(m@distrib))
    return(if (diagonal) log_link())
  }
  # the positive numbers of a matrix whose link cannot be chosen
  if (isTRUE(startsWith(m@parameters[[name]]$link, "log link of the square root")) || grepl("^(residual_sd|residual_scale|loading)\\[", name)) {
    return(if (startsWith(m@parameters[[name]]$link, "log link")) log_link())
  }
  link <- parameter_links(m@parameters[[name]], m)$link
  if (is.null(link) || link@name == "identity") NULL else link
}

# The parameter in whose equation a path is: `mu` for `mu:nl():A`.
parameter_of_path <- function(path, f) {
  known <- names(f@data$model@parameters)
  known[vapply(known, function(p) path == p || startsWith(path, paste0(p, ":")), TRUE)][1L]
}
