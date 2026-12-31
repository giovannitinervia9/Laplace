# The profile of the likelihood along one number of the criterion.

#' Profile log-likelihood along one estimate
#'
#' Computes the profile marginal log-likelihood and likelihood ratio confidence interval for one parameter \eqn{t} of a
#' model fitted by \code{\link{laplace}}.
#'
#' With \eqn{V_p(t) = \min_{u_{-t}} V(t, u_{-t})} the minimum of the negative marginal log-likelihood over all other
#' parameters \eqn{u_{-t}}, the profile log-likelihood is \eqn{\ell_p(t) = -V_p(t)} and the signed root is
#' \deqn{r(t) = \operatorname{sign}(t - \hat{t})\sqrt{2\bigl\{V_p(t) - V(\hat{u})\bigr\}},}
#' where \eqn{\hat{t}} is the estimate of \eqn{t} at the full-fit minimum \eqn{V(\hat{u})} (Chen and Jennrich, 1996).
#' The likelihood ratio confidence interval contains the values \eqn{t} with
#' \eqn{2\{V_p(t) - V(\hat{u})\} \le \chi^2_{1,\,\mathrm{level}}}, with endpoints located on the signed-root scale
#' (Venzon and Moolgavkar, 1988).
#'
#' The profile can be computed for estimated hyperparameters (smoothing parameters, standard deviations of random effects,
#' and other penalty parameters) and for unpenalized coefficients. In a model with random effects or smooth terms, the
#' coefficients need a fit by \code{\link{ml}}.
#' In a model with break-points that are common to all rows, the positions are estimated again at every value; the
#' positions themselves have no profile, and \code{\link{confint.laplace_fit}} gives their intervals.
#' When the profile log-likelihood is not quadratic, the Wald confidence interval can differ from the likelihood ratio
#' interval.
#' Press the Esc key to stop the computation.
#'
#' @section Usage:
#' ```r
#' profile(fitted, ..., parameter, level = 0.95, points = 21)
#' ```
#'
#' @param fitted A model fitted by \code{\link{laplace}}. A fit that did not converge, a fit made with
#'   `laplace_control(keep_data = FALSE)`, and a model whose break-points have random effects are refused.
#' @param ... Additional arguments, which are not used. An argument here is an error.
#' @param parameter The name of one estimate, such as `"mu:random(1 | id):sigma"`. Estimates that are held, left out, or
#'   chosen among candidates, random effects, smooth basis coefficients, and unpenalized coefficients integrated out under
#'   \code{\link{reml}} are refused.
#' @param level A finite number strictly between `0` and `1` for the confidence level of the likelihood ratio interval.
#'   The default is `0.95`.
#' @param points A whole number of at least `2` for the number of points spaced evenly in the signed root \eqn{r(t)}
#'   between the interval endpoints (in addition to points evaluated during the search). The default is `21`.
#'
#' @return A `laplace_profile` value with slots `@parameter`, `@level`, `@points`, and `@interval`. The slot
#'   `@points` is a data frame with columns `value`, `log_likelihood`, `signed_root` (linear when the profile is
#'   quadratic), and `state` (`"found"`, `"better than the fit"`, or `"not converged"`). The slot `@interval` is a one-row
#'   data frame in the format of \code{\link{confint.laplace_fit}}.
#' @references
#' Venzon, D. J. and Moolgavkar, S. H. (1988). A method for computing profile-likelihood-based confidence intervals.
#'   *Applied Statistics*, 37(1), 87--94. \doi{10.2307/2347496}
#'
#' Chen, J.-S. and Jennrich, R. I. (1996). The signed root deviance profile and confidence intervals in maximum likelihood
#'   analysis. *Journal of the American Statistical Association*, 91(435), 993--998. \doi{10.1080/01621459.1996.10476969}
#' @seealso \code{\link{plot.laplace_profile}}, \code{\link{confint.laplace_fit}}, \code{\link{lr_test}},
#'   \code{\link{ml}}, \code{\link{reml}}
#' @examples
#' \dontrun{
#' m <- laplace_model(
#'   response = weight,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 1 + Time + random(1 | Chick))
#' )
#' f <- laplace(model = m, data = ChickWeight)
#' pr <- profile(fitted = f, parameter = "mu:random(1 | Chick):sigma")
#' pr@interval
#' }
#' @importFrom stats profile
#' @name profile.laplace_fit
S7::method(profile, fit_class) <- function(fitted, ..., parameter, level = 0.95, points = 21) {
  where <- "`profile()`"
  refuse_dots("profile()", ...)
  check_required(missing(parameter), "parameter", where)
  check_number(level, "level", where, lower = 0, upper = 1, closed = FALSE)
  check_number(points, "points", where, lower = 2, whole = TRUE)
  check_converged(fitted, where)
  check_rows_kept(fitted, where)
  rows <- estimate_rows(fitted, level, conditional_covariance(), where)
  row <- rows[check_estimates(parameter, rows, where, "parameter"), ]
  if (nrow(row) > 1L) {
    stop_laplace("invalid_value", "`parameter` must be one name.", where = where, argument = "parameter")
  }
  by_criterion <- value_of_row(ask_fit(fitted, "certificate", where = where)$summary, "route") == "marginal_criterion"
  if (row$integrated && by_criterion) {
    stop_laplace(
      "not_applicable", paste0("`", row$name, "` is integrated out of the likelihood, which therefore has no profile along it."),
      "Fit with `outer_criterion = ml()` to have a profile of the coefficients.", where, "parameter"
    )
  }
  if (row$pair && !row$first) {
    stop_laplace(
      "not_applicable", paste0("`", row$name, "` is estimated together with the other numbers of its matrix, and has no profile of its own."),
      "`confint()` has its Wald interval.", where, "parameter"
    )
  }
  t <- ask_fit(
    fitted, "profile", equation = row$equation, term = row$term, name = row$label, level = level, points = points,
    data = fitted@data, where = where
  )
  ends <- t$interval[c("lower", "upper", "lower_state", "upper_state")]
  p <- t$points
  if (row$precision) {
    p <- p[rev(seq_len(nrow(p))), ]
    p$value <- 1 / p$value^2
    p$signed_root <- -p$signed_root
  }
  if (row$pair) {
    p$value <- tanh(p$value)
    ends[c("lower", "upper")] <- tanh(ends[c("lower", "upper")])
  }
  states <- c(estimated = "found", below_the_fit = "better than the fit", not_converged = "not converged")
  profile_class(
    parameter = row$name, level = level,
    points = data.frame(value = p$value, log_likelihood = -p$criterion, signed_root = p$signed_root, state = unname(states[p$state])),
    interval = interval_table(row, ends)
  )
}

S7::method(print, profile_class) <- function(x, ...) {
  cat("Profile of the log-likelihood along `", x@parameter, "`, ", counted(nrow(x@points), "value"), "\n", sep = "")
  print(printed_table(
    x@interval, paste0(format(100 * x@level), "% confidence interval, likelihood ratio")
  ))
  invisible(x)
}

#' Plot a likelihood profile
#'
#' Draws the profile log-likelihood curve, the estimate, and the likelihood ratio confidence interval from a
#' \code{\link{profile.laplace_fit}} object using ggplot2, and returns the plot invisibly.
#'
#' Points whose estimation state is `"not converged"` are omitted from the plotted curve.
#' The vertical axis is the profile log-likelihood minus its maximum over the plotted points, so the curve has its top at
#' `0`.
#' The orange point is the estimate. The orange bar is the confidence interval. With `level` the confidence level in
#' `x@level`, let \eqn{\chi^2_{1,\,\mathrm{level}}} be the quantile at `level` of the chi-squared distribution with one
#' degree of freedom (Venzon and Moolgavkar, 1988; Chen and Jennrich, 1996). The bar is at the height
#' \eqn{-\chi^2_{1,\,\mathrm{level}} / 2}. The interval has the values whose log-likelihood is above this height.
#' When an end of the interval is not finite, the bar stops at the last plotted value on that side.
#'
#' @section Usage:
#' ```r
#' plot(x, ...)
#' ```
#'
#' @param x A profile returned by \code{\link{profile.laplace_fit}}.
#' @param ... Additional arguments, which are not used. An argument here is an error.
#'
#' @return The ggplot2 plot object, returned invisibly.
#' @references
#' Venzon, D. J. and Moolgavkar, S. H. (1988). A method for computing profile-likelihood-based confidence intervals.
#'   *Applied Statistics*, 37(1), 87--94. \doi{10.2307/2347496}
#'
#' Chen, J.-S. and Jennrich, R. I. (1996). The signed root deviance profile and confidence intervals in maximum likelihood
#'   analysis. *Journal of the American Statistical Association*, 91(435), 993--998. \doi{10.1080/01621459.1996.10476969}
#' @seealso \code{\link{profile.laplace_fit}}, \code{\link{confint.laplace_fit}}, \code{\link{lr_test}},
#'   \code{\link{plot.laplace_fit}}
#' @examples
#' \dontrun{
#' m <- laplace_model(
#'   response = weight,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 1 + Time + random(1 | Chick))
#' )
#' f <- laplace(model = m, data = ChickWeight)
#' pr <- profile(fitted = f, parameter = "mu:random(1 | Chick):sigma")
#' plot(x = pr)
#' }
#' @name plot.laplace_profile
S7::method(plot, profile_class) <- function(x, y, ...) {
  refuse_dots("plot()", ...)
  p <- x@points[x@points$state != "not converged", ]
  top <- max(p$log_likelihood)
  line <- if (nrow(p) > 3L) stats::spline(p$value, p$log_likelihood - top, n = 300L) else list(x = p$value, y = p$log_likelihood - top)
  ends <- unlist(x@interval[c("lower", "upper")])
  open <- !is.finite(ends)
  ends[open] <- range(p$value)[open]
  drop <- -stats::qchisq(x@level, 1) / 2
  show_plot(
    ggplot2::ggplot(data.frame(x = line$x, y = line$y), ggplot2::aes(x = .data$x, y = .data$y)) +
      ggplot2::geom_line(colour = draw_blue, linewidth = 0.9) + draw_interval(ends[1L], x@interval$estimate, ends[2L], drop) +
      ggplot2::labs(x = own_name(x@parameter), y = "log-likelihood - maximum", title = x@parameter) + draw_theme()
  )
}

# The name of a parameter without its equation and its term: "sigma" for `mu:random(1 | g):sigma`.
own_name <- function(parameter) ifelse(grepl("):", parameter, fixed = TRUE), sub("^.*\\):", "", parameter), sub("^[^:]*:", "", parameter))
