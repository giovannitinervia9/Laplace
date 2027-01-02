#' Davies' score test for break-points
#'
#' Builds a score test specification that is passed to `test` of \code{\link{break_point_test}} for a
#' \code{\link{seg}} term.
#' It computes the p-value from the distribution of the largest score statistic across candidate break-point positions
#' without fitting new models under the alternative.
#'
#' Let \eqn{T = \max_c U_c^\top J_c^{-1} U_c} be the largest score statistic across the candidate positions \eqn{c},
#' where \eqn{U_c} is the score vector for adding a slope change at \eqn{c} and \eqn{J_c} is its estimated covariance
#' matrix (see \code{\link{break_point_test}}).
#' When the slope-change parameter `gamma` has an intercept-only equation (one coefficient), the p-value is Davies'
#' upper bound on the tail probability of the supremum of a chi-squared process with one degree of freedom (Davies,
#' 1987).
#' That bound is cut at `1`. In large samples the test therefore rejects a true null hypothesis at most as often as its
#' nominal level.
#' When the equation of `gamma` has more than one coefficient, `davies_test()` draws `10000` vectors \eqn{U^*} from a
#' mean-zero multivariate normal distribution with the estimated covariance matrix across all candidate positions.
#' For each draw \eqn{U^*} with subvector \eqn{U_c^*} at position \eqn{c}, it computes
#' \eqn{\max_c U_c^{*\top} J_c^{-1} U_c^*}.
#' With \eqn{m} draws that are at least \eqn{T}, the p-value is \eqn{(1 + m) / 10001}.
#' The estimated smoothing parameters, standard deviations of random effects, and other hyperparameters are treated as
#' known.
#' `davies_test()` is refused for \code{\link{jump}} and \code{\link{jseg}} because Davies' bound requires a statistic
#' that changes smoothly with the break-point position.
#' For these terms use \code{\link{max_score_test}} or \code{\link{bootstrap_test}}.
#'
#' @return A `laplace_break_point_test` specification.
#' @references
#' Davies, R. B. (1987). Hypothesis testing when a nuisance parameter is present only under the alternative. *Biometrika*,
#'   74(1), 33--43. \doi{10.1093/biomet/74.1.33}
#' @seealso \code{\link{break_point_test}}, \code{\link{bootstrap_test}}, \code{\link{max_score_test}}, \code{\link{seg}},
#'   \code{\link{confint.laplace_fit}}
#' @examples
#' davies_test()
#' @export
davies_test <- function() {
  exact_arguments("davies_test")
  break_point_method_class(name = "davies_test", values = list())
}

#' Largest score test for a jump
#'
#' Builds a score test specification that is passed to `test` of \code{\link{break_point_test}} for a \code{\link{jump}}
#' or \code{\link{jseg}} term.
#' It computes the p-value from draws of a normal distribution, while \code{\link{bootstrap_test}} fits the model again to
#' simulated responses.
#' The time of `max_score_test()` changes little with the model, so it is the faster of the two when one fit of the model
#' takes long, and the slower one when the model is simple.
#'
#' Let \eqn{T = \max_c U_c^\top J_c^{-1} U_c} be the largest score statistic across the candidate positions \eqn{c}, where
#' \eqn{U_c} is the score vector for adding a change at \eqn{c} and \eqn{J_c} is its estimated covariance matrix (see
#' \code{\link{break_point_test}}).
#' `max_score_test()` draws `10000` vectors \eqn{U^*} from a normal distribution with mean zero and the estimated
#' covariance matrix of the scores across all candidate positions.
#' For each draw, with subvector \eqn{U_c^*} at position \eqn{c}, it computes \eqn{\max_c U_c^{*\top} J_c^{-1} U_c^*}.
#' With \eqn{m} draws in which this maximum is at least \eqn{T}, the p-value is \eqn{(1 + m) / 10001} (Hansen, 1996).
#'
#' The normal distribution of the scores holds in large samples, and \code{\link{bootstrap_test}} does not need it.
#' The estimated smoothing parameters, standard deviations of random effects, and other hyperparameters are treated as
#' known.
#' When the model of the null hypothesis has break-points, their estimated positions are treated as known too.
#' The test can then reject too seldom, and \code{\link{break_point_test}} gives a warning.
#'
#' `max_score_test()` is refused for \code{\link{seg}}, whose score test is \code{\link{davies_test}}.
#'
#' @param seed An integer from `0` to `.Machine$integer.max` for the random number generator of the draws, or `NULL`. If
#'   `NULL` (the default), a seed is drawn from R's random number generator, so `set.seed()` gives the same result.
#'
#' @return A `laplace_break_point_test` specification.
#' @references
#' Hansen, B. E. (1996). Inference when a nuisance parameter is not identified under the null hypothesis. *Econometrica*,
#'   64(2), 413--430. \doi{10.2307/2171789}
#' @seealso \code{\link{break_point_test}}, \code{\link{bootstrap_test}}, \code{\link{davies_test}}, \code{\link{jump}},
#'   \code{\link{jseg}}
#' @examples
#' max_score_test(seed = 1)
#' @export
max_score_test <- function(seed = NULL) {
  exact_arguments("max_score_test")
  break_point_method_class(name = "max_score_test", values = list(seed = check_test_seed(seed, "`max_score_test()`")))
}

check_test_seed <- function(seed, where) {
  if (is.null(seed)) return(NULL)
  check_number(seed, "seed", where, lower = 0, upper = .Machine$integer.max, whole = TRUE)
}

#' Parametric bootstrap test for break-points
#'
#' Builds a parametric bootstrap test specification that is passed to `test` of \code{\link{break_point_test}}.
#' It simulates responses from the fitted model with \eqn{k} break-points and fits that model again to each simulated
#' response to compute the p-value.
#'
#' Let \eqn{T} be the observed test statistic from \code{\link{break_point_test}}.
#' Each bootstrap replicate draws new random effects (when present) and a new response vector from the fitted model
#' with \eqn{k} break-points.
#' It then fits the model with \eqn{k} break-points again while estimating its break-point positions again, and computes
#' the same score statistic \eqn{T_b}.
#' Leaving out any simulated response whose fitted model did not converge, let \eqn{B} be the number of replicates that
#' converged (returned in `nsim_used`).
#' The p-value is
#' \deqn{p = \frac{1 + \sum_{b=1}^{B} \mathbf{1}(T_b \ge T)}{1 + B}}
#' (Davison and Hinkley, 1997), where \eqn{\mathbf{1}(T_b \ge T)} equals `1` if \eqn{T_b \ge T} and `0` otherwise.
#' The computation time is approximately that of `nsim` model fits.
#' In \code{\link{break_point_test}}, `bootstrap_test()` is refused for censored responses and responses that have more
#' than one column.
#'
#' @param nsim Whole number (from `19` to `.Machine$integer.max`) of simulated responses. The smallest possible p-value
#'   is `1 / (nsim + 1)`, which is `0.005` for the default `199`.
#' @param seed An integer from `0` to `.Machine$integer.max` for the random number generator of the bootstrap
#'   simulations, or `NULL`. If `NULL` (the default), a seed is drawn from R's random number generator, so `set.seed()`
#'   gives the same result.
#'
#' @return A `laplace_break_point_test` specification.
#' @references
#' Davison, A. C. and Hinkley, D. V. (1997). *Bootstrap Methods and their Application*. Cambridge University Press.
#'   \doi{10.1017/cbo9780511802843}
#' @seealso \code{\link{break_point_test}}, \code{\link{davies_test}}, \code{\link{max_score_test}}, \code{\link{seg}}, \code{\link{jump}},
#'   \code{\link{jseg}}
#' @examples
#' bootstrap_test(nsim = 199, seed = 1)
#' @export
bootstrap_test <- function(nsim = 199, seed = NULL) {
  exact_arguments("bootstrap_test")
  where <- "`bootstrap_test()`"
  nsim <- check_number(nsim, "nsim", where, lower = 19, upper = .Machine$integer.max, whole = TRUE)
  break_point_method_class(name = "bootstrap_test", values = list(nsim = nsim, seed = check_test_seed(seed, where)))
}

#' Test for the number of break-points
#'
#' Tests the null hypothesis of \eqn{k} break-points against \eqn{k + 1} break-points for one or more
#' \code{\link{seg}} (Muggeo, 2003), \code{\link{jump}}, or \code{\link{jseg}} terms of a model fitted by
#' \code{\link{laplace}}.
#'
#' For a term that has \eqn{K} break-points in `object`, the default tests each \eqn{k = 0, \dots, K - 1}, which gives
#' \eqn{K} rows.
#' Whenever \eqn{k < K}, the model is fitted again with \eqn{k} break-points in that term and their positions estimated
#' again, while the other terms stay in the model.
#' With \eqn{k = 0}, a \code{\link{seg}} or \code{\link{jseg}} term with `linear = TRUE` leaves its straight line in the
#' equation, whereas a \code{\link{seg}} or \code{\link{jseg}} term with `linear = FALSE` and a \code{\link{jump}} term
#' leave nothing.
#' When \eqn{k = K}, `object` itself is tested, and nothing is fitted again.
#'
#' At each candidate position \eqn{c} for the added break-point, let \eqn{U_c} be the derivative of the log-likelihood of
#' the model with \eqn{k} break-points with respect to the coefficients of the added change at \eqn{c}, evaluated where
#' those coefficients are `0`.
#' Let \eqn{J_c} be the covariance matrix of \eqn{U_c} after estimating the other coefficients.
#' The score statistic is
#' \deqn{T = \max_c \, U_c^\top J_c^{-1} U_c,}
#' so the model with \eqn{k + 1} break-points is not fitted.
#' For a slope change in \code{\link{seg}}, the candidate positions \eqn{c} are `50` evenly spaced values across the
#' explanatory variable; for a jump in \code{\link{jump}} or \code{\link{jseg}}, they are the midpoints between adjacent
#' distinct values of the explanatory variable, at most `200`.
#' Only candidate positions that have at least three distinct values of the explanatory variable on each side are used, or
#' `break_point_min_values` of them if the model was fitted with that argument of \code{\link{laplace_control}}.
#'
#' Under the null hypothesis of \eqn{k} break-points, the position of the added break-point exists only under the
#' alternative hypothesis, and \eqn{T} is the largest of the statistics across candidate positions.
#' For both reasons, \eqn{T} does not follow a chi-squared distribution (Davies, 1987).
#' The p-value is computed by \code{\link{davies_test}} (Davies, 1987), \code{\link{max_score_test}} (Hansen, 1996), or
#' \code{\link{bootstrap_test}} (Davison and Hinkley, 1997).
#' When the result has more than one row, the p-values are not adjusted for the number of rows.
#'
#' A warning of class `laplace_warning_not_converged` is issued if a refitted model with \eqn{k} break-points did not
#' converge.
#' A warning of class `laplace_warning_break_point_test` is issued if more than `5` per cent of simulated responses in
#' \code{\link{bootstrap_test}} give no statistic, and if \code{\link{max_score_test}} is used with \eqn{k > 0}, when it
#' can reject too seldom.
#'
#' @param object A converged model fitted by \code{\link{laplace}} that contains at least one \code{\link{seg}},
#'   \code{\link{jump}}, or \code{\link{jseg}} term. A fit made with
#'   `laplace_control(keep_data = FALSE)` and terms whose break-points change with the groups are refused.
#' @param term Character vector naming one or more break-point terms as they appear in the model, such as `"mu:seg(x)"`,
#'   or `NULL`. If `NULL` (the default), every break-point term in `object` is tested. Names that are not break-point terms
#'   of `object` are refused.
#' @param npsi Whole numbers \eqn{k} from `0` to \eqn{K} (where \eqn{K} is the number of break-points of the term in
#'   `object`) for the null numbers of break-points to test against \eqn{k + 1}, or `NULL`. If `NULL` (the default), every
#'   \eqn{k} from `0` to \eqn{K - 1} is tested. Passing `npsi = K` tests the fitted model against one more break-point
#'   without refitting.
#' @param test A test specification from \code{\link{davies_test}}, \code{\link{max_score_test}}, or
#'   \code{\link{bootstrap_test}}, or `NULL`. If `NULL`
#'   (the default), \code{\link{davies_test}} is used for \code{\link{seg}} terms and \code{\link{bootstrap_test}} is
#'   used for \code{\link{jump}} and \code{\link{jseg}} terms. \code{\link{davies_test}} is refused for `jump()` and
#'   `jseg()`, \code{\link{max_score_test}} is refused for `seg()`, and \code{\link{bootstrap_test}} is refused for a response that is censored or has more than one column.
#'
#' @return A data frame with one row for each tested combination of `term` and `npsi`. Its columns are `term`,
#'   `npsi_null` (\eqn{k}), `npsi_alternative` (\eqn{k + 1}), `psi` (candidate position where the statistic is largest),
#'   `statistic` (\eqn{T}), `p` (p-value), `test` (`"davies_test"`, `"max_score_test"`, or `"bootstrap_test"`), and
#'   `nsim_used` (number of simulated responses whose fitted model converged, or `NA` without a bootstrap).
#' @references
#' Davies, R. B. (1987). Hypothesis testing when a nuisance parameter is present only under the alternative. *Biometrika*,
#'   74(1), 33--43. \doi{10.1093/biomet/74.1.33}
#'
#' Davison, A. C. and Hinkley, D. V. (1997). *Bootstrap Methods and their Application*. Cambridge University Press.
#'   \doi{10.1017/cbo9780511802843}
#'
#' Hansen, B. E. (1996). Inference when a nuisance parameter is not identified under the null hypothesis. *Econometrica*,
#'   64(2), 413--430. \doi{10.2307/2171789}
#'
#' Muggeo, V. M. R. (2003). Estimating regression models with unknown break-points. *Statistics in Medicine*, 22(19),
#'   3055--3071. \doi{10.1002/sim.1545}
#' @seealso \code{\link{davies_test}}, \code{\link{max_score_test}}, \code{\link{bootstrap_test}}, \code{\link{seg}}, \code{\link{jump}},
#'   \code{\link{confint.laplace_fit}}
#' @examples
#' \dontrun{
#' m <- laplace_model(
#'   response = dist,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 1 + seg(x = speed))
#' )
#' f <- laplace(model = m, data = cars)
#' break_point_test(object = f)
#' break_point_test(object = f, npsi = 1)
#' break_point_test(object = f, test = bootstrap_test(nsim = 99, seed = 1))
#' }
#' @export
break_point_test <- function(object, term = NULL, npsi = NULL, test = NULL) {
  exact_arguments("break_point_test")
  where <- "`break_point_test()`"
  check_required(missing(object), "object", where)
  check_object(object, fit_class, "object", where, "laplace()")
  check_converged(object, where)
  check_rows_kept(object, where)
  terms <- names(object@names$bends)
  if (length(terms) == 0L) {
    stop_laplace("not_applicable", "the model has no `seg()`, `jump()` or `jseg()`.", where = where)
  }
  if (is.null(term)) {
    term <- terms
  } else if (!is.character(term) || length(term) == 0L || !all(term %in% terms)) {
    stop_laplace("unknown_name", paste0("`term` must be one of ", quoted(terms), "."), where = where, argument = "term")
  }
  if (!is.null(test)) check_object(test, break_point_method_class, "test", where, "davies_test()`, `max_score_test()` or `bootstrap_test()")
  if (!is.null(npsi)) {
    for (k in npsi) check_number(k, "npsi", where, lower = 0, whole = TRUE)
    if (length(npsi) == 0L) stop_laplace("invalid_value", "`npsi` is empty.", where = where, argument = "npsi")
  }
  found <- lapply(stats::setNames(term, term), function(name) break_point_term(object@model, name))
  for (name in term) {
    v <- found[[name]]
    if (length(object@names$bends[[name]]$groupings) > 0L) {
      stop_laplace(
        "not_available", paste0("the break-points of `", name, "` change with the groups, and this version has no test for them."),
        where = where
      )
    }
    if (v$fn != "seg" && !is.null(test) && test@name == "davies_test") {
      stop_laplace(
        "invalid_value", paste0("`davies_test()` is for `seg()` only, and `", name, "` has a jump."),
        "Use `max_score_test()` or `bootstrap_test()`.", where, "test"
      )
    }
    if (v$fn == "seg" && !is.null(test) && test@name == "max_score_test") {
      stop_laplace(
        "invalid_value", paste0("`max_score_test()` is for `jump()` and `jseg()`, and `", name, "` is a change of slope."),
        "Use `davies_test()` or `bootstrap_test()`.", where, "test"
      )
    }
    if (any(npsi > v$npsi)) {
      stop_laplace(
        "invalid_value", paste0("`npsi` can be at most ", v$npsi, ", the break-points of `", name, "` in the fitted model."),
        where = where, argument = "npsi"
      )
    }
  }
  rows <- lapply(term, function(name) {
    v <- found[[name]]
    method <- if (!is.null(test)) test else if (v$fn == "seg") davies_test() else bootstrap_test()
    do.call(rbind, lapply(if (is.null(npsi)) seq_len(v$npsi) - 1L else npsi, function(k) {
      one_break_point_test(object, name, v, k, method, where)
    }))
  })
  printed_table(do.call(rbind, rows), "Tests for the number of break-points")
}

# The values of the term with break-points of this path, and the path of its equation.
break_point_term <- function(m, name) {
  out <- NULL
  walk_model(
    m, on_equation = function(eq, paths) {
      for (tm in eq@terms) if (paths_below(paths, tm@label)[1L] == name) out <<- c(tm@values, equation = paths[1L])
      eq
    },
    on_term = function(tm, paths) tm, on_block = function(b, paths) b
  )
  out
}

# The model with `k` break-points in the term `name`. Without any, the straight line of a `seg()` stays in the equation.
with_break_points <- function(m, name, k) {
  walk_model(
    m,
    on_equation = function(eq, paths) {
      if (k == 0) eq@terms <- Filter(function(tm) paths_below(paths, tm@label)[1L] != name, eq@terms)
      eq
    },
    on_term = function(tm, paths) {
      if (paths[1L] == name) {
        v <- tm@values
        index <- as.integer(sub("^.*\\[([0-9]+)\\]$", "\\1", names(v$subformulas)))
        v$subformulas <- v$subformulas[index <= k]
        v$npsi <- k
        v["psi"] <- list(NULL)
        tm@values <- v
      }
      tm
    },
    on_block = function(b, paths) b
  )
}

one_break_point_test <- function(f, name, v, k, method, where) {
  data <- f@data
  if (k < v$npsi) {
    data$model <- with_break_points(data$model, name, k)
    model <- with_break_points(f@model, name, k)
    request <- fit_request(
      model = model, data = NULL, outer_criterion = f@options$outer_criterion,
      sparse_criterion = if (is.null(f@options$sparse_criterion)) bic() else f@options$sparse_criterion,
      control = f@options$control, device = f@options$device, seed = f@options$seed, where = where, made = data
    )
    start_library(request$threads)
    handle <- new.env(parent = emptyenv())
    handle$fitted <- run_fit(request, 0, where)$fit
    f <- marginal_fit_class(
      model = model, call = f@call, options = f@options, data = data, names = request$names, versions = f@versions,
      handle = handle
    )
    if (convergence(f)@state == "not_converged") {
      warning(warningCondition(
        paste0(where, ": the model with ", k, " break-points in `", name, "` did not converge, and its row can be wrong."),
        class = c("laplace_warning_not_converged", "laplace_warning"), call = NULL
      ))
    }
  }
  by_bootstrap <- method@name == "bootstrap_test"
  seed <- if (method@name != "davies_test") method@values$seed %||% sample.int(.Machine$integer.max, 1L)
  t <- ask_fit(
    f, "break_point_test", equation = f@names$equations[[v$equation]], column = v$variable,
    change = switch(v$fn, seg = "slope", jump = "jump", jseg = "slope_and_jump"),
    method = if (by_bootstrap) "bootstrap" else "score", samples = if (by_bootstrap) method@values$nsim, seed = seed,
    data = data, where = where
  )$break_point_test
  if (nzchar(t$note)) {
    warning(warningCondition(
      paste0(where, ": `", name, "`, ", k, " against ", k + 1, " break-points: ", plain_words(t$note)),
      class = c("laplace_warning_break_point_test", "laplace_warning"), call = NULL
    ))
  }
  data.frame(
    term = name, npsi_null = as.integer(k), npsi_alternative = as.integer(k + 1), psi = t$place, statistic = t$statistic,
    p = t$p_value, test = method@name, nsim_used = if (by_bootstrap) as.integer(t$samples_used) else NA_integer_
  )
}
