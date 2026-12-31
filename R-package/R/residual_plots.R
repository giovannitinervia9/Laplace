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
#' For a continuous response, the plot draws the density of the observed response over the density of each simulated response.
#'
#' For a response of whole numbers or ordered categories, each point is the number of observations that have one value of the
#' response. The grey column behind the point is the distribution of the same number in the simulated responses. It is darkest
#' at the number that occurs most often, so shades are compared within one column. When the response has more than 30 values,
#' neighbouring values are joined.
#'
#' For a response of 0 and 1, the observations are divided into at most ten groups of similar size, in the order of their
#' fitted probability of 1. Each point is the proportion of 1 in one group, at the mean fitted probability of the group. The
#' grey column is the distribution of the same proportion in the simulated responses. Both axes use the scale
#' \eqn{\arcsin(\sqrt{p})} of the probability \eqn{p}, which spreads out the values near `0` and `1`.
#'
#' The simulated responses have new random effects, as with \code{\link{simulated_effects}}. The fitted probabilities of a model
#' with random effects are then averages over the distribution of the random effects. In a model for a response of 0 and 1 with
#' \code{\link{gas}} or \code{\link{hidden_markov_distrib}}, each observation is drawn given the earlier observations of its
#' series and the estimated random effects.
#'
#' A point or a curve outside the simulated ones shows where the model fails to describe the response. Responses with several
#' columns, censored responses, and \code{\link{box_cox_response}} or \code{\link{yeo_johnson_response}} are refused when
#' \code{\link{plot.laplace_fit}} draws the plot.
#'
#' @param nsim A whole number of at least `1` for the number of simulated responses, or `NULL`. If `NULL` (the default), a
#'   continuous response has `20`. The other responses have `1000` with up to 2000 observations, and fewer with more
#'   observations, but at least `20`.
#' @param difference If `TRUE`, the vertical axis is the difference from the mean of the simulated responses: the mean density at
#'   each value, the mean number of observations, or the mean proportion of 1. With many observations the differences show what the
#'   values hide. If `FALSE` (the default), the vertical axis is the density, the number or the proportion itself.
#'
#' @return A `laplace_plot` specification.
#' @seealso \code{\link{plot.laplace_fit}}, \code{\link{simulate.laplace_fit}}, \code{\link{residual_plot}}
#' @examples
#' simulation_plot(nsim = 50)
#' simulation_plot(difference = TRUE)
#' @export
simulation_plot <- function(nsim = NULL, difference = FALSE) {
  exact_arguments("simulation_plot")
  plot_class(name = "simulation_plot", values = list(
    nsim = if (!is.null(nsim)) check_number(nsim, "nsim", "`simulation_plot()`", lower = 1, whole = TRUE),
    difference = check_flag(difference, "difference", "`simulation_plot()`")
  ))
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

# The arguments of `gas()` or of the hidden states, `NULL` in a model without them.
own_series <- function(f) {
  m <- f@data$model
  own <- if (m@distrib@name == "hidden_markov") m@distrib@values
  walk_model(m, function(eq, paths) eq, function(tm, paths) {
    if (tm@kind == "gas" && is.null(own)) own <<- tm@values
    tm
  }, function(b, paths) b)
  own
}

# The series and the time of each row, of `gas()` or of the hidden states.
series_of_rows <- function(f) {
  own <- own_series(f)
  n <- f@data$rows
  if (is.null(own)) return(list(series = rep(1L, n), time = seq_len(n)))
  read <- function(x, other) {
    name <- if (is.null(x) || is.character(x)) x else column_text(x)
    if (is.null(name)) other else columns_of_rows(f)[[name]] %||% other
  }
  list(series = read(own$by, rep(1L, n)), time = read(own$time, seq_len(n)))
}

draw_simulations <- function(f, nsim, difference) {
  y <- unlist(response_roles(f@data$model@response))
  if (length(y) != 1L || f@data$model@response@name %in% transformed_responses) {
    stop_laplace("not_available", "`simulation_plot()` draws a response of one column, without censoring or a transform.", where = "`plot()`")
  }
  observed <- as.numeric(columns_of_rows(f)[[y]])
  law <- base_law(f@data$model@distrib)@name
  if (law == "bernoulli") return(draw_simulated_shares(f, nsim, difference, observed, y))
  if (law == "ordinal" || univariate_laws[[law]]$discrete) return(draw_simulated_counts(f, nsim, difference, observed, y))
  drawn <- simulate(f, nsim = nsim %||% 20)
  ends <- range(observed, unlist(drawn), na.rm = TRUE)
  curve <- function(v) stats::density(v[!is.na(v)], from = ends[1L], to = ends[2L], n = 512L)$y
  heights <- vapply(drawn, curve, numeric(512L))
  middle <- if (difference) rowMeans(heights) else 0
  x <- seq(ends[1L], ends[2L], length.out = 512L)
  long <- data.frame(x = x, density = as.vector(heights - middle), draw = rep(names(drawn), each = 512L))
  ggplot2::ggplot(long, ggplot2::aes(x = .data$x, y = .data$density)) +
    ggplot2::geom_line(ggplot2::aes(group = .data$draw, colour = "simulated"), linewidth = 0.3) +
    ggplot2::geom_line(ggplot2::aes(colour = "observed"), data = data.frame(x = x, density = curve(observed) - middle), linewidth = 0.9) +
    ggplot2::scale_colour_manual(values = c(observed = draw_blue, simulated = "grey60"), name = NULL) +
    ggplot2::labs(x = y, y = simulated_label("density", difference)) + draw_theme()
}

simulated_label <- function(name, difference) if (difference) paste0(name, ",\ndifference from the simulated mean") else name

# Fewer draws for many rows, where each draw takes longer.
number_of_draws <- function(nsim, rows) nsim %||% min(1000, max(20, floor(2e6 / rows)))

# How many observations have each value of the response, in the data and in the simulated responses.
draw_simulated_counts <- function(f, nsim, difference, observed, y) {
  nsim <- number_of_draws(nsim, length(observed))
  drawn <- draws_of(f)
  part <- drawn(min(nsim, 100))
  ends <- range(observed, stats::quantile(part, c(0.005, 0.995), na.rm = TRUE, type = 1L))
  # neighbouring values are joined when there are more than 30
  width <- ceiling((diff(ends) + 1) / 30)
  bars <- ceiling((diff(ends) + 1) / width)
  counted <- function(v) {
    bar <- (v - ends[1L]) %/% width + 1
    tabulate(bar[!is.na(bar) & bar > 0], bars)
  }
  counts <- count_draws(drawn, nsim, counted, bars, part)
  middle <- ends[1L] + (seq_len(bars) - 1) * width + (width - 1) / 2
  points <- data.frame(x = middle, observed = counted(observed))
  labels <- response_labels(f@data)
  draw_shades(points, shades_of(counts, middle - 0.4 * width, middle + 0.4 * width), if (difference) rowMeans(counts)) +
    (if (!is.null(labels)) ggplot2::scale_x_continuous(breaks = seq_along(labels), labels = labels, minor_breaks = NULL)) +
    ggplot2::scale_y_continuous(breaks = function(range) unique(floor(pretty(range)))) +
    ggplot2::labs(x = y, y = simulated_label("number of observations", difference))
}

# A function that draws responses as a matrix with one column for each.
draws_of <- function(f) function(k) matrix(unlist(lapply(simulate(f, nsim = k), as.numeric), use.names = FALSE), ncol = k)

# `counted()` of each of `nsim` draws, 100 at a time, so that never all of them are in memory; `part`, the first ones.
count_draws <- function(drawn, nsim, counted, rows, part = drawn(min(nsim, 100))) {
  counts <- matrix(apply(part, 2L, counted), nrow = rows)
  while (ncol(counts) < nsim) counts <- cbind(counts, matrix(apply(drawn(min(nsim - ncol(counts), 100)), 2L, counted), nrow = rows))
  counts
}

# A response of 0 and 1: the proportion of 1 in groups of observations with similar fitted probabilities. With random effects the
# groups follow the probabilities at effects 0 and the draws have new effects: groups made with the estimated effects, which come
# from the same responses, put a quarter of the points outside the simulated ones when the model is right.
draw_simulated_shares <- function(f, nsim, difference, observed, y) {
  nsim <- number_of_draws(nsim, length(observed))
  effects <- length(f@names$effects) > 0L && is.null(own_series(f))
  p <- if (effects) predict(f, what = moment_values(), effects = zero_effects())$mean else fitted(f, what = moment_values())$mean
  known <- !is.na(p) & !is.na(observed)
  p <- p[known]
  observed <- observed[known]
  distinct <- signif(p, 10L)
  group <- if (length(unique(distinct)) <= 10L) {
    match(distinct, sort(unique(distinct)))
  } else {
    k <- min(10L, max(2L, length(p) %/% 10L))
    as.integer(factor(findInterval(p, stats::quantile(p, seq_len(k - 1L) / k), left.open = TRUE)))
  }
  size <- tabulate(group)
  ones <- function(v) tabulate(group[v == 1], length(size))
  counts <- if (effects) {
    count_draws(function(k) draws_of(f)(k)[known, , drop = FALSE], nsim, ones, length(size))
  } else {
    matrix(vapply(seq_len(nsim), function(k) ones(stats::runif(length(p)) < p), integer(length(size))), nrow = length(size))
  }
  points <- data.frame(x = if (effects) rowMeans(counts) / size else as.vector(tapply(p, group, mean)), observed = as.vector(tapply(observed, group, mean)))
  # columns of one width on the scale of the axis
  at <- asin(sqrt(points$x))
  half <- 0.45 * min(0.04, max(0.01, min(diff(sort(at)), 0.04)))
  edge <- function(a) sin(pmin(pmax(a, 0), pi / 2))^2
  shades <- shades_of(counts, edge(at - half), edge(at + half), size)
  ticks <- c(0, 0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98, 1)
  scale <- list(limits = c(0, 1), breaks = ticks, labels = ticks, minor_breaks = NULL, transform = "asn")
  draw_shades(points, shades, if (difference) rowMeans(counts) / size) + do.call(ggplot2::scale_x_continuous, scale) +
    (if (!difference) do.call(ggplot2::scale_y_continuous, scale)) +
    ggplot2::labs(x = "fitted probability", y = simulated_label(paste("proportion of", y, "= 1"), difference))
}

# The distribution of each row of `counts` over the simulated responses, as thin rectangles from `xmin` to `xmax`. The shade is
# relative to the most frequent number of the row. With `size`, the numbers are divided by it.
shades_of <- function(counts, xmin, xmax, size = NULL) {
  do.call(rbind, lapply(seq_len(nrow(counts)), function(i) {
    n <- counts[i, ]
    top <- if (is.null(size)) Inf else size[i]
    # the mirror images keep at 0 and at `top` what the smoothing would move outside
    seen <- c(n, -1 - n, if (is.finite(top)) 2 * top + 1 - n)
    bw <- max(0.5, 0.9 * min(stats::sd(n), stats::IQR(n) / 1.34, na.rm = TRUE) * length(n)^(-0.2))
    from <- max(0, min(n) - 3 * bw)
    to <- min(top, max(n) + 3 * bw)
    d <- stats::density(seen, bw = bw, from = from, to = to, n = 128L)
    half <- (d$x[2L] - d$x[1L]) / 2
    out <- data.frame(
      column = i, xmin = xmin[i], xmax = xmax[i], ymin = pmax(d$x - half, 0), ymax = pmin(d$x + half, top), shade = pmin(pmax(d$y / max(d$y), 0), 1)
    )
    out <- out[out$shade > 0.01, ]
    if (!is.null(size)) out[c("ymin", "ymax")] <- out[c("ymin", "ymax")] / size[i]
    out
  }))
}

# `middle`: what the vertical axis is the difference from, one number for each point.
draw_shades <- function(points, shades, middle = NULL) {
  if (!is.null(middle)) {
    points$observed <- points$observed - middle
    shades[c("ymin", "ymax")] <- shades[c("ymin", "ymax")] - middle[shades$column]
  }
  ggplot2::ggplot(points, ggplot2::aes(x = .data$x, y = .data$observed)) +
    ggplot2::geom_rect(
      ggplot2::aes(
        xmin = .data$xmin, xmax = .data$xmax, ymin = .data$ymin, ymax = .data$ymax, alpha = .data$shade, fill = "simulated"
      ),
      data = shades, inherit.aes = FALSE
    ) +
    ggplot2::geom_point(ggplot2::aes(colour = "observed"), size = 2) + ggplot2::scale_alpha_identity() +
    ggplot2::scale_fill_manual(values = c(simulated = "grey55"), name = NULL) +
    ggplot2::scale_colour_manual(values = c(observed = draw_blue), name = NULL) +
    ggplot2::guides(
      colour = ggplot2::guide_legend(order = 1L), fill = ggplot2::guide_legend(order = 2L, override.aes = list(alpha = 1))
    ) + draw_theme()
}
