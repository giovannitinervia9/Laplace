# The plots that need the residuals of a fit or responses drawn from it.

#' Plot the residuals
#'
#' Requests a plot of the quantile residuals in `what` of \code{\link{plot.laplace_fit}}.
#'
#' Without `against`, the plot is a normal quantile-quantile plot of the residuals from \code{\link{quantile_residuals}}.
#' The shaded band has pointwise coverage probability `level` from \code{\link{plot.laplace_fit}} when the model is
#' correctly specified and the estimates are close to the true values: for the \eqn{i}-th smallest of \eqn{n} residuals,
#' the endpoints are \eqn{\Phi^{-1}\bigl(q_{(1 - \mathrm{level}) / 2}\bigr)} and
#' \eqn{\Phi^{-1}\bigl(q_{(1 + \mathrm{level}) / 2}\bigr)}, where \eqn{\Phi} is the standard Gaussian distribution function
#' and \eqn{q_p} is the \eqn{p}-quantile of the beta distribution with parameters \eqn{i} and \eqn{n + 1 - i}.
#' With `against`, the residuals are plotted against one variable of the model, where they should have mean `0` and
#' constant spread.
#'
#' @param against The name of a variable of the model in quotes, such as `"age"`, or `NULL`. If `NULL` (the default), a
#'   normal quantile-quantile plot is drawn. Matrix variables are refused when \code{\link{plot.laplace_fit}} draws
#'   the plot.
#'
#' @return A `laplace_plot` specification.
#' @seealso \code{\link{plot.laplace_fit}}, \code{\link{residuals.laplace_fit}}, \code{\link{autocorrelation_plot}},
#'   \code{\link{simulation_plot}}
#' @examples
#' residual_plot(against = "Time")
#' @export
residual_plot <- function(against = NULL) {
  exact_arguments("residual_plot")
  if (!is.null(against) && (!is.character(against) || length(against) != 1L || is.na(against))) {
    stop_laplace(
      "invalid_value", "`against` must be the name of one variable, such as `\"age\"`.", where = "`residual_plot()`", argument = "against"
    )
  }
  plot_class(name = "residual_plot", values = list(against = against))
}

#' Plot the autocorrelation of the residuals
#'
#' Requests a plot of the autocorrelations of the quantile residuals in `what` of \code{\link{plot.laplace_fit}}.
#'
#' Let \eqn{e_t} be the quantile residual at time \eqn{t} of a series (or its square when `squared = TRUE`), and let
#' \eqn{r_t = e_t - \bar{e}}, where \eqn{\bar{e}} is the mean of \eqn{e_t} over all rows. The autocorrelation at lag
#' \eqn{h} is \eqn{\sum r_t r_{t + h} / \sum r_t^2}, where the sums run over all series and no product joins two series.
#' Partial autocorrelations are computed from these autocorrelations by the Durbin-Levinson recursion. The dotted lines
#' lie at \eqn{\pm z_{(1 + \mathrm{level}) / 2} / \sqrt{n}}, where \eqn{n} is the number of residuals and \eqn{z_p} is the
#' \eqn{p}-quantile of the standard Gaussian distribution for `level` in \code{\link{plot.laplace_fit}}.
#'
#' The row order and the series are defined by `time` and `by` in \code{\link{gas}} or
#' \code{\link{hidden_markov_distrib}}. In a model without them, all rows form a single series in the order of the data.
#'
#' @param partial If `TRUE`, draws the partial autocorrelations. If `FALSE` (the default), draws the autocorrelations.
#' @param squared If `TRUE`, uses the squares of the residuals, whose autocorrelation detects time-varying spread. If
#'   `FALSE` (the default), uses the residuals themselves.
#'
#' @return A `laplace_plot` specification.
#' @seealso \code{\link{plot.laplace_fit}}, \code{\link{residual_plot}}, \code{\link{gas}}
#' @examples
#' autocorrelation_plot(squared = TRUE)
#' @export
autocorrelation_plot <- function(partial = FALSE, squared = FALSE) {
  exact_arguments("autocorrelation_plot")
  where <- "`autocorrelation_plot()`"
  plot_class(
    name = "autocorrelation_plot",
    values = list(partial = check_flag(partial, "partial", where), squared = check_flag(squared, "squared", where))
  )
}

#' Plot the response beside simulated responses
#'
#' Requests a plot in `what` of \code{\link{plot.laplace_fit}} that compares the observed response with responses drawn
#' from the fitted model by \code{\link{simulate.laplace_fit}}.
#'
#' The plot overlays the empirical cumulative distribution function of the observed response on those of `nsim` simulated
#' responses drawn with \code{\link{simulated_effects}}. Regions where the observed curve departs from the simulated curves
#' show where the model fails to describe the response. Responses with several columns, censored responses, and
#' \code{\link{box_cox_response}} or \code{\link{yeo_johnson_response}} are refused when \code{\link{plot.laplace_fit}} draws the plot.
#'
#' @param nsim A whole number of at least `1` (at most `1e6` when \code{\link{plot.laplace_fit}} draws the plot) for the
#'   number of simulated responses.
#'
#' @return A `laplace_plot` specification.
#' @seealso \code{\link{plot.laplace_fit}}, \code{\link{simulate.laplace_fit}}, \code{\link{residual_plot}}
#' @examples
#' simulation_plot(nsim = 50)
#' @export
simulation_plot <- function(nsim = 20) {
  exact_arguments("simulation_plot")
  plot_class(name = "simulation_plot", values = list(nsim = check_number(nsim, "nsim", "`simulation_plot()`", lower = 1, whole = TRUE)))
}

draw_residuals <- function(f, against, level) {
  r <- residuals(f)$residual
  if (is.null(against)) {
    numbers <- data.frame(residual = sort(r))
    i <- seq_len(nrow(numbers))
    n <- length(i)
    numbers$expected <- stats::qnorm(stats::ppoints(n, a = 0.5))
    numbers$lower <- stats::qnorm(stats::qbeta((1 - level) / 2, i, n + 1 - i))
    numbers$upper <- stats::qnorm(stats::qbeta((1 + level) / 2, i, n + 1 - i))
    return(
      ggplot2::ggplot(numbers, ggplot2::aes(x = .data$expected, y = .data$residual)) +
        ggplot2::geom_ribbon(ggplot2::aes(ymin = .data$lower, ymax = .data$upper), fill = "grey50", alpha = 0.2) +
        ggplot2::geom_abline(linetype = "dotted") + ggplot2::geom_point(colour = draw_blue, size = 1) +
        ggplot2::labs(x = "standard Gaussian quantile", y = "quantile residual") + draw_theme()
    )
  }
  known <- names(f@data$learned$variables)
  x <- columns_of_rows(f)[[against]]
  if (is.null(x) || is.matrix(x)) {
    near <- did_you_mean(against, known)
    stop_laplace(
      "unknown_name", paste0("the model has no variable `", against, "`."), if (!is.null(near)) paste0("Did you mean `", near, "`?"),
      "`plot()`", "what"
    )
  }
  numbers <- stats::setNames(data.frame(x, r), c(against, "residual"))
  p <- ggplot2::ggplot(numbers, ggplot2::aes(x = .data[[against]], y = .data$residual))
  p <- p + if (is.numeric(x)) ggplot2::geom_point(colour = draw_blue, size = 1) else ggplot2::geom_boxplot(colour = draw_blue)
  p + ggplot2::geom_hline(yintercept = 0, linetype = "dotted") + ggplot2::labs(x = against, y = "quantile residual") + draw_theme()
}

columns_of_rows <- function(f) {
  if (isTRUE(f@data$without_rows)) {
    stop_laplace(
      "not_applicable", "the fitted model was made with `keep_data = FALSE` and does not have the data.",
      "Fit it again with `keep_data = TRUE` for this plot.", "`plot()`"
    )
  }
  f@data$columns
}

draw_autocorrelation <- function(f, partial, squared, level) {
  r <- residuals(f)$residual
  if (squared) r <- r^2
  at <- series_of_rows(f)
  values <- lapply(split(seq_along(r), at$series), function(i) (r - mean(r))[i[order(at$time[i])]])
  n <- length(r)
  lags <- seq_len(min(floor(10 * log10(n)), max(lengths(values)) - 1L))
  rho <- vapply(lags, function(h) {
    sum(vapply(values, function(v) if (length(v) > h) sum(v[seq_len(length(v) - h)] * v[-seq_len(h)]) else 0, 1))
  }, 1) / sum(unlist(values)^2)
  if (partial) rho <- partial_of(rho)
  z <- stats::qnorm((1 + level) / 2) / sqrt(n)
  ggplot2::ggplot(data.frame(lag = lags, autocorrelation = rho), ggplot2::aes(x = .data$lag, y = .data$autocorrelation)) +
    ggplot2::geom_hline(yintercept = c(-z, z), linetype = "dotted") + ggplot2::geom_hline(yintercept = 0) +
    ggplot2::geom_segment(ggplot2::aes(xend = .data$lag, yend = 0), colour = draw_blue, linewidth = 0.9) +
    ggplot2::labs(x = "lag", y = paste0(if (partial) "partial ", "autocorrelation of the ", if (squared) "squared ", "residuals")) + draw_theme()
}

# Durbin and Levinson: the last coefficient of each autoregression with these autocorrelations.
partial_of <- function(rho) {
  phi <- numeric(0)
  vapply(seq_along(rho), function(k) {
    last <- if (k == 1L) rho[1L] else (rho[k] - sum(phi * rho[(k - 1L):1L])) / (1 - sum(phi * rho[seq_len(k - 1L)]))
    phi <<- c(phi - last * rev(phi), last)
    last
  }, 1)
}

# The series and the time of each row, of `gas()` or of the hidden states.
series_of_rows <- function(f) {
  m <- f@data$model
  own <- if (m@distrib@name == "hidden_markov") m@distrib@values
  walk_model(m, function(eq, paths) eq, function(tm, paths) {
    if (tm@kind == "gas" && is.null(own)) own <<- tm@values
    tm
  }, function(b, paths) b)
  n <- f@data$rows
  if (is.null(own)) return(list(series = rep(1L, n), time = seq_len(n)))
  read <- function(x, other) {
    name <- if (is.null(x) || is.character(x)) x else column_text(x)
    if (is.null(name)) other else columns_of_rows(f)[[name]] %||% other
  }
  list(series = read(own$by, rep(1L, n)), time = read(own$time, seq_len(n)))
}

draw_simulations <- function(f, nsim) {
  y <- unlist(response_roles(f@data$model@response))
  if (length(y) != 1L || f@data$model@response@name %in% transformed_responses) {
    stop_laplace("not_available", "`simulation_plot()` draws a response of one column, without censoring or a transform.", where = "`plot()`")
  }
  drawn <- simulate(f, nsim = nsim)
  long <- data.frame(value = as.numeric(unlist(lapply(drawn, as.numeric))), draw = rep(names(drawn), each = nrow(drawn)))
  observed <- data.frame(value = as.numeric(columns_of_rows(f)[[y]]))
  ggplot2::ggplot(long, ggplot2::aes(x = .data$value)) +
    ggplot2::stat_ecdf(ggplot2::aes(group = .data$draw), colour = "grey60", linewidth = 0.3) +
    ggplot2::stat_ecdf(data = observed, colour = draw_blue, linewidth = 0.9) +
    ggplot2::labs(x = y, y = "share of the rows at most this value") + draw_theme()
}
