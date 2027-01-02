#' Select curve plots for a fitted model
#'
#' Builds a plot specification that draws smooth and break-point curves when passed to `what` of
#' \code{\link{plot.laplace_fit}}.
#'
#' Values come from \code{\link{term_curve}}. Each one-variable `s()`, `te()`, `seg()`, `jump()`, or `jseg()` term is
#' drawn as a line with a dotted line at `0`. The plot adds a rug of observed values when `keep_data = TRUE`. It adds a
#' confidence band, which is omitted when `se` is `NA`.
#' The vertical axis names what the curve is added to, which is the parameter on the scale of its link. For example, a curve
#' of `sigma` with \code{\link{log_link}} has the axis `effect on log(sigma)`.
#'
#' For `seg()`, `jump()` and `jseg()`, an orange point at the bottom of the plot marks the estimated position of each
#' break-point. The orange bar through it is the confidence interval of that position, from
#' \code{\link{confint.laplace_fit}}.
#' At the position of a jump the line has a gap. The points and the bars need `keep_data = TRUE`. They are left out when the
#' positions depend on other variables.
#'
#' Each two-variable curve is drawn as a map of colours with contour lines. The observed pairs of values are small points
#' when `keep_data = TRUE`. The map covers the whole rectangle between the smallest and the largest values, also where there
#' are no observations.
#'
#' With a factor `by` and `separate_panels = FALSE`, the curves of all the levels are in one plot, each with its colour.
#' With `separate_panels = TRUE`, they are in one panel for each level. When `keep_data = TRUE`, the curve of a level goes
#' from the smallest to the largest value of the variable that the level has in the data. Each of these curves is centered by
#' itself, so the vertical distance between two of them is not the difference between the two levels.
#' \code{\link{prediction_plot}} compares the levels.
#'
#' With `partial_residuals = TRUE`, let \eqn{x_i} be the value in row \eqn{i}, \eqn{\hat{f}(x_i)} the curve at \eqn{x_i}, and
#' \eqn{r_i} the residual of the row on the scale of the curve. The plot has one point for each row, at the height
#' \eqn{\hat{f}(x_i) + r_i}. When the shape of the curve is right, the points lie evenly around it.
#'
#' For a curve of `mu` with \code{\link{identity_link}}, \eqn{r_i = y_i - \hat{\mu}_i}, where \eqn{y_i} is the response and
#' \eqn{\hat{\mu}_i} the fitted `mu`. For the other curves \eqn{r_i} is the working residual \eqn{U_i / I_i}. Here \eqn{U_i} is
#' the derivative of the log-density of row \eqn{i} with respect to the linear predictor of the curve, and \eqn{I_i} is its
#' expected information, which is the expected value of \eqn{U_i^2}. With \code{\link{poisson_distrib}} and
#' \code{\link{log_link}}, \eqn{r_i = (y_i - \hat{\mu}_i) / \hat{\mu}_i}. For a censored response \eqn{I_i} is minus the second
#' derivative of the log-density, and a row where it is not positive has no point.
#'
#' @param term Character vector of curve term names, such as `"mu:s(age)"`, or `NULL`, which draws every curve of the
#'   model. Curves of more than two variables are refused when \code{\link{plot.laplace_fit}} draws the plot.
#' @param separate_panels If `TRUE`, draws the curves of a factor `by` in one panel for each level. If `FALSE` (the
#'   default), draws them together. A surface of two variables always has one panel for each level.
#'
#' @param partial_residuals If `TRUE`, adds the partial residuals as points. They are available for a curve of one variable
#'   when `keep_data = TRUE`. With \code{\link{gas}}, \code{\link{hidden_markov_distrib}}, \code{\link{mixture_distrib}} and
#'   `by`, or break-points that differ between levels, only the curves of `mu` with \code{\link{identity_link}} have them.
#'   Curves without them are drawn without points. The plot is refused when no curve has them.
#' @param band The confidence band of the curves, from \code{\link{standard_error_band}} (the default) or
#'   \code{\link{position_band}}. The second is for curves with break-points, and takes longer.
#'
#' @return A plot specification of class `laplace_plot`.
#' @seealso \code{\link{plot.laplace_fit}}, \code{\link{term_curve}}, \code{\link{random_effects_plot}},
#'   \code{\link{prediction_plot}}
#' @examples
#' curve_plot()
#' curve_plot(term = "mu:s(age)")
#' curve_plot(separate_panels = TRUE)
#' @export
curve_plot <- function(term = NULL, separate_panels = FALSE, partial_residuals = FALSE, band = standard_error_band()) {
  exact_arguments("curve_plot")
  check_object(band, band_class, "band", "`curve_plot()`", "position_band()")
  plot_class(
    name = "curve_plot",
    values = list(
      term = term, separate_panels = check_flag(separate_panels, "separate_panels", "`curve_plot()`"),
      partial_residuals = check_flag(partial_residuals, "partial_residuals", "`curve_plot()`"), band = band@name
    )
  )
}

#' Draw the band of a curve from its standard errors
#'
#' Builds the default of `band` in \code{\link{curve_plot}}: the band is made of the confidence intervals of the curve at
#' each value of the variable.
#'
#' Let \eqn{\hat{f}(x)} be the curve at the value \eqn{x}, \eqn{\mathrm{se}(x)} its standard error, and
#' \eqn{z_q = \Phi^{-1}(q)} the \eqn{q}-quantile of the standard normal distribution. With the probability `level` of
#' \code{\link{plot.laplace_fit}}, the band at \eqn{x} is
#' \eqn{\hat{f}(x) \pm z_{(1 + \mathrm{level})/2}\,\mathrm{se}(x)}.
#'
#' Near a break-point this band is too narrow, because the curve has a corner or a gap whose position is uncertain. In
#' simulations with 200 rows and `level = 0.95`, the band near the position contained the true curve of
#' \code{\link{seg}} in 70 to 94 per cent of the samples, and that of \code{\link{jump}} and \code{\link{jseg}} in 20 to
#' 77 per cent. \code{\link{position_band}} is closer to the level.
#'
#' @return A band specification of class `laplace_band`.
#' @seealso \code{\link{position_band}}, \code{\link{curve_plot}}, \code{\link{plot.laplace_fit}}
#' @examples
#' curve_plot(band = standard_error_band())
#' @export
standard_error_band <- function() {
  exact_arguments("standard_error_band")
  band_class(name = "standard_errors", values = list())
}

#' Draw the band of a curve with break-points that includes the uncertainty of their position
#'
#' Builds a band for `band` in \code{\link{curve_plot}} that stays close to its confidence level near the break-points of
#' \code{\link{seg}}, \code{\link{jump}} and \code{\link{jseg}}.
#'
#' For `seg()`, the model is fitted again with the break-point held at many positions. At each value of the variable, the band
#' contains the values of the curve that the likelihood ratio test does not reject.
#'
#' For `jump()` and `jseg()`, take a value of the variable inside the confidence interval of a position. The break-point can
#' be on either side of this value, so the band contains both the interval of the curve before the jump and that of the curve
#' after it. Outside the interval of the position, the band is that of \code{\link{standard_error_band}}.
#'
#' In simulations with 200 rows and `level = 0.95`, the band near the position contained the true curve in 86 to 95 per cent
#' of the samples with `seg()`, and in 92 to 95 per cent with `jump()` and `jseg()`.
#'
#' The fit needs `keep_data = TRUE`, and the positions must be the same for all the rows. The other curves of the plot keep
#' the band of \code{\link{standard_error_band}}. The plot is refused when no curve has such positions.
#'
#' @return A band specification of class `laplace_band`.
#' @seealso \code{\link{standard_error_band}}, \code{\link{curve_plot}}, \code{\link{seg}}, \code{\link{jump}},
#'   \code{\link{jseg}}
#' @examples
#' curve_plot(band = position_band())
#' curve_plot(term = "mu:seg(age)", band = position_band())
#' @export
position_band <- function() {
  exact_arguments("position_band")
  band_class(name = "position", values = list())
}

#' Select random-effects plots for a fitted model
#'
#' Builds a plot specification that draws the estimated random effects of each grouping ordered from smallest to largest
#' with their confidence intervals when passed to `what` of \code{\link{plot.laplace_fit}}.
#'
#' Values and standard errors come from \code{\link{random_effects}}. There is one panel for each combination of column,
#' parameter, and grouping.
#' The effects are on the scale of the link of their equation, which the horizontal axis names, for example
#' `effect on log(mu)`.
#' When a grouping has more than `50` levels, their names are left out and the vertical axis gives their number.
#' With the probability `level` of \code{\link{plot.laplace_fit}}, let \eqn{\hat{u}} be an estimated random effect,
#' \eqn{\mathrm{se}(\hat{u})} its standard error, and \eqn{z_q = \Phi^{-1}(q)} the \eqn{q}-quantile of the standard normal
#' distribution. Each interval is \eqn{\hat{u} \pm z_{(1 + \mathrm{level})/2}\,\mathrm{se}(\hat{u})}.
#'
#' @return A plot specification of class `laplace_plot`.
#' @seealso \code{\link{plot.laplace_fit}}, \code{\link{random_effects}}, \code{\link{curve_plot}},
#'   \code{\link{prediction_plot}}
#' @examples
#' random_effects_plot()
#' @export
random_effects_plot <- function() {
  exact_arguments("random_effects_plot")
  plot_class(name = "random_effects_plot", values = list())
}

#' Select prediction plots for a fitted model
#'
#' Builds a plot specification that draws predicted distrib parameters against one explanatory variable with their
#' confidence intervals when passed to `what` of \code{\link{plot.laplace_fit}}.
#'
#' Variables not in `over` or `at` are held at their lower median (numeric variables), first level (factors), or `FALSE`
#' (logical variables), as shown in the plot subtitle, using \code{\link{predict.laplace_fit}}.
#' Along `over`, numeric variables use `100` evenly spaced points from minimum to maximum, factors use all levels, and
#' logical variables use `FALSE` and `TRUE`.
#' When `at` has the levels of a factor and `over` is numeric, the line of a level goes from the smallest to the
#' largest value of `over` that the level has in the data. This needs `keep_data = TRUE`.
#' A parameter that is the same for all the lines has one dark grey line.
#' Random effects of a grouping are set to `0` unless that grouping appears in `over` or `at`.
#' Matrix explanatory variables cannot be used in `over` or held at a typical value and are refused when
#' \code{\link{plot.laplace_fit}} draws the plot.
#'
#' @param over Name of the explanatory variable on the horizontal axis, such as `"age"`.
#' @param parameters Result of \code{\link{parameter_values}} that selects which parameters to draw and whether to use the
#'   equation scale, or of \code{\link{moment_values}} or \code{\link{quantile_values}}. Quantiles are drawn without an
#'   interval.
#' @param at Named list of fixed values for other explanatory variables, such as `list(sex = c("F", "M"), dose = 2)`.
#'   Variables with multiple values produce separate lines, each with its colour. Including `over` in `at` is refused.
#' @param observed If `TRUE`, draws the observed responses as points. With factors in `at`, only the rows with those levels
#'   are drawn. The predictions must be values that the response can be compared with: `mu` on its own scale, of a distrib
#'   whose `mu` is on the scale of the response, or the mean or the quantiles. The other parameters are refused, and so are
#'   fits with `keep_data = FALSE`.
#'
#' @return A plot specification of class `laplace_plot`.
#' @seealso \code{\link{plot.laplace_fit}}, \code{\link{parameter_values}}, \code{\link{predict.laplace_fit}},
#'   \code{\link{curve_plot}}, \code{\link{random_effects_plot}}
#' @examples
#' prediction_plot(over = "Time")
#' prediction_plot(
#'   over = "age",
#'   parameters = parameter_values(names = "mu"),
#'   at = list(sex = c("F", "M"))
#' )
#' @export
prediction_plot <- function(over, parameters = parameter_values(), at = list(), observed = FALSE) {
  exact_arguments("prediction_plot")
  where <- "`prediction_plot()`"
  check_required(missing(over), "over", where)
  if (!is.character(over) || length(over) != 1L || is.na(over)) {
    stop_laplace("invalid_value", "`over` must be the name of one variable, such as `\"age\"`.", where = where, argument = "over")
  }
  check_object(parameters, quantity_class, "parameters", where, "parameter_values()")
  if (!is.list(at) || (length(at) > 0L && (is.null(names(at)) || !all(nzchar(names(at)))))) {
    stop_laplace("invalid_value", "`at` must be a list with names, such as `list(sex = \"F\")`.", where = where, argument = "at")
  }
  if (over %in% names(at)) {
    stop_laplace("invalid_value", paste0("`", over, "` is both `over` and in `at`."), where = where, argument = "at")
  }
  plot_class(name = "prediction_plot", values = list(over = over, parameters = parameters, at = at, observed = check_flag(observed, "observed", where)))
}

#' Plot a series and its model
#'
#' Requests a plot of the series of a model with \code{\link{gas}} or \code{\link{hidden_markov_distrib}} in `what` of
#' \code{\link{plot.laplace_fit}}.
#'
#' With `gas()`, the plot shows for each time the observed response, the median of its fitted distrib, and the interval
#' between two quantiles of that distrib. The fitted distrib of a row uses the rows before it and not the row itself. With the
#' probability `level` of \code{\link{plot.laplace_fit}}, the two quantiles are those at \eqn{(1 - \mathrm{level}) / 2} and
#' \eqn{(1 + \mathrm{level}) / 2}. When the model is right, about a proportion `level` of the responses lie in the interval. The
#' interval does not include the uncertainty of the estimates.
#'
#' With hidden states, each response has the colour of its most probable state. The dark line is the fitted `mu` of
#' that state. The line is left out when `mu` is not on the scale of the response. Below the series, the height of each
#' colour is the probability of the state given the whole series, from \code{\link{state_probabilities}}.
#'
#' With `by` in `gas()` or in `hidden_markov_distrib()`, each series has its own panel.
#'
#' The plot needs one response that is not censored. Models without `gas()` and without hidden states are refused.
#'
#' @param series Values of the column `by` that name the series to draw, at most six, or `NULL`, which draws the first six.
#'
#' @return A plot specification of class `laplace_plot`.
#' @seealso \code{\link{plot.laplace_fit}}, \code{\link{state_probabilities}}, \code{\link{autocorrelation_plot}}
#' @examples
#' series_plot()
#' @export
series_plot <- function(series = NULL) {
  exact_arguments("series_plot")
  if (length(series) > 6L) {
    stop_laplace("invalid_value", "`series` names at most 6 series.", where = "`series_plot()`", argument = "series")
  }
  plot_class(name = "series_plot", values = list(series = series))
}

draw_series <- function(f, series, level) {
  one_response_only(f, "series_plot()")
  if (is.null(own_series(f))) {
    stop_laplace("not_applicable", "`series_plot()` needs `gas()` or `hidden_markov_distrib()` in the model.", where = "`plot()`", argument = "what")
  }
  y <- response_roles(f@data$model@response)$y
  if (is.null(y)) stop_laplace("not_available", "`series_plot()` draws one response that is not censored.", where = "`plot()`")
  at <- series_of_rows(f)
  own <- own_series(f)
  name_of <- function(x) if (is.null(x) || is.character(x)) x else column_text(x)
  time <- name_of(own$time) %||% "row"
  known <- if (is.factor(at$series)) intersect(levels(at$series), unique(as.character(at$series))) else as.character(unique(at$series))
  chosen <- as.character(series %||% utils::head(known, 6L))
  if (!all(chosen %in% known)) {
    if (is.null(own$by)) {
      stop_laplace("not_applicable", "the model has one series: `series` needs a column `by`.", "Write `series_plot()`.", "`series_plot()`", "series")
    }
    stop_laplace(
      "unknown_name", paste0("the model has no series `", setdiff(chosen, known)[1L], "`."),
      paste0("Its series are ", quoted(utils::head(known, 10L)), if (length(known) > 10L) " and others", "."), "`series_plot()`", "series"
    )
  }
  rows <- data.frame(series = factor(as.character(at$series), levels = chosen), time = at$time, y = as.numeric(columns_of_rows(f)[[y]]))
  left <- length(known) - length(chosen)
  caption <- if (left > 0L) paste(length(chosen), "of", length(known), "series")
  if (f@data$model@distrib@name == "hidden_markov") return(draw_states(f, rows, chosen, time, y, caption))
  ends <- fitted(f, what = quantile_values(probabilities = c((1 - level) / 2, 0.5, (1 + level) / 2)))
  rows[c("lower", "middle", "upper")] <- ends
  rows <- rows[!is.na(rows$series), ]
  rows <- rows[order(rows$series, rows$time), ]
  interval <- paste0(format(100 * level), "% interval")
  p <- ggplot2::ggplot(rows, ggplot2::aes(x = .data$time)) +
    ggplot2::geom_ribbon(ggplot2::aes(ymin = .data$lower, ymax = .data$upper, fill = interval), alpha = 0.18) +
    ggplot2::geom_line(ggplot2::aes(y = .data$y), colour = "grey60", linewidth = 0.3, na.rm = TRUE) +
    ggplot2::geom_point(ggplot2::aes(y = .data$y, colour = "observed"), size = 1, na.rm = TRUE) +
    ggplot2::geom_line(ggplot2::aes(y = .data$middle, colour = "predicted median"), linewidth = 0.9) +
    ggplot2::scale_colour_manual(values = c(observed = "grey35", `predicted median` = draw_blue), name = NULL) +
    ggplot2::scale_fill_manual(values = stats::setNames(draw_blue, interval), name = NULL) +
    ggplot2::labs(x = time, y = y, caption = caption) + draw_theme()
  if (length(chosen) > 1L) p + ggplot2::facet_wrap(ggplot2::vars(.data$series), scales = "free_x") else p
}

# A series with hidden states: the responses in the colour of their most probable state, the `mu` of that state, and the probabilities.
draw_states <- function(f, rows, chosen, time, y, caption) {
  shares <- as.matrix(state_probabilities(f))
  k <- max.col(replace(shares, is.na(shares), 0), ties.method = "first")
  states <- as.character(seq_len(ncol(shares)))
  rows$state <- factor(states[k], levels = states)
  mu <- fitted(f)
  mu <- mu[intersect(paste0("mu[", states, "]"), names(mu))]
  law <- base_law(f@data$model@distrib)@name
  if (length(mu) == length(states) && !(law %in% c("lognormal1", "binomial", "betabinom"))) rows$level <- as.matrix(mu)[cbind(seq_along(k), k)]
  colours <- colours_of(states)
  drawn <- lapply(chosen, function(one) {
    own <- which(rows$series == one)
    own <- own[order(rows$time[own])]
    d <- rows[own, ]
    top <- ggplot2::ggplot(d, ggplot2::aes(x = .data$time, y = .data$y)) +
      ggplot2::geom_line(colour = "grey75", linewidth = 0.3, na.rm = TRUE) +
      ggplot2::geom_point(ggplot2::aes(colour = .data$state), size = 1.1, na.rm = TRUE, show.legend = TRUE) +
      (if (!is.null(d$level)) ggplot2::geom_step(ggplot2::aes(y = .data$level), colour = "grey25", linewidth = 0.6)) +
      ggplot2::scale_colour_manual(values = colours, name = "state", drop = FALSE) +
      ggplot2::labs(x = NULL, y = y, title = if (length(chosen) > 1L) one) + draw_theme()
    long <- data.frame(time = rep(d$time, ncol(shares)), state = factor(rep(states, each = nrow(d)), levels = states), share = as.vector(shares[own, ]))
    strip <- ggplot2::ggplot(long, ggplot2::aes(x = .data$time, y = .data$share, fill = .data$state)) +
      ggplot2::geom_area(alpha = 0.65, show.legend = FALSE) + ggplot2::scale_fill_manual(values = colours) +
      ggplot2::scale_y_continuous(breaks = c(0, 0.5, 1), expand = c(0, 0)) + ggplot2::labs(x = time, y = "probability") + draw_theme()
    list(top, strip)
  })
  # the strips are under their series, three series beside each other at most
  n <- length(chosen)
  across <- if (n > 4L) 3L else min(n, 2L)
  order <- unlist(lapply(split(seq_len(n), (seq_len(n) - 1L) %/% across), function(i) {
    blank <- rep(list(patchwork::plot_spacer()), across - length(i))
    c(lapply(drawn[i], `[[`, 1L), blank, lapply(drawn[i], `[[`, 2L), blank)
  }), recursive = FALSE, use.names = FALSE)
  patchwork::wrap_plots(order, ncol = across) +
    patchwork::plot_layout(heights = rep(c(3, 1), ceiling(n / across)), guides = "collect") +
    patchwork::plot_annotation(caption = caption, theme = ggplot2::theme(legend.position = "bottom"))
}

#' Plot a fitted model
#'
#' Draws the diagnostics, curves, random effects, or predicted parameters of a model fitted by \code{\link{laplace}} using
#' ggplot2. It returns the plot invisibly.
#'
#' By default (`what = diagnostic_plot()`), `plot()` draws the diagnostics of the fit, which compare the response with the
#' model.
#'
#' \itemize{
#'   \item \code{\link{curve_plot}} draws the smooth and break-point curves.
#'   \item \code{\link{random_effects_plot}} draws group random effects.
#'   \item \code{\link{prediction_plot}} draws predicted parameters along one explanatory variable.
#'   \item \code{\link{series_plot}} draws a series with the predictions of `gas()` or the hidden states.
#'   \item \code{\link{residual_plot}} draws quantile residuals.
#'   \item \code{\link{residual_fitted_plot}} draws the quantile residuals against the fitted value.
#'   \item \code{\link{autocorrelation_plot}} draws residual autocorrelations.
#'   \item \code{\link{response_plot}} draws the response against its fitted value.
#'   \item \code{\link{roc_plot}} draws the ROC curve of a response of 0 and 1.
#'   \item \code{\link{simulation_plot}} compares observed and simulated responses.
#' }
#'
#' Keep the returned ggplot2 object to adjust its appearance.
#'
#' @section Usage:
#' ```r
#' plot(x, ..., what = diagnostic_plot(), level = 0.95)
#' ```
#'
#' @param x A model fitted by \code{\link{laplace}}.
#' @param ... Additional arguments, which are not used. An argument here is an error.
#' @param what Result of \code{\link{diagnostic_plot}}, \code{\link{curve_plot}}, \code{\link{random_effects_plot}},
#'   \code{\link{prediction_plot}}, \code{\link{residual_plot}}, \code{\link{residual_fitted_plot}},
#'   \code{\link{autocorrelation_plot}}, \code{\link{response_plot}}, \code{\link{roc_plot}}, or
#'   \code{\link{simulation_plot}}. `curve_plot()` requires a curve of one or two variables. `random_effects_plot()` requires a
#'   `random()` term.
#' @param level Probability level of the confidence intervals, and of the bands in \code{\link{residual_plot}},
#'   \code{\link{residual_fitted_plot}} and \code{\link{autocorrelation_plot}}, strictly between `0` and `1`.
#'
#' @return The ggplot2 plot object, returned invisibly.
#' @seealso \code{\link{diagnostic_plot}}, \code{\link{curve_plot}}, \code{\link{random_effects_plot}},
#'   \code{\link{prediction_plot}}
#' @examples
#' \dontrun{
#' m <- laplace_model(
#'   response = weight,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 1 + Time + random(1 | Chick))
#' )
#' f <- laplace(model = m, data = ChickWeight)
#' plot(x = f)
#' plot(x = f, what = random_effects_plot())
#' p <- plot(x = f, what = prediction_plot(over = "Time"))
#' p + ggplot2::theme_minimal()
#' }
#' @importFrom ggplot2 .data
#' @name plot.laplace_fit
S7::method(plot, fit_class) <- function(x, y, ..., what = diagnostic_plot(), level = 0.95) {
  refuse_dots("plot()", ...)
  check_object(what, plot_class, "what", "`plot()`", "diagnostic_plot()")
  check_number(level, "level", "`plot()`", lower = 0, upper = 1, closed = FALSE)
  if (what@name == "diagnostic_plot") {
    made <- draw_diagnostics(x, level)
    if (!is.null(made)) return(show_plot(made))
    small <- names(Filter(function(curve) length(curve$variables) <= 2L, c(x@names$smooths, x@names$bends)))
    if (length(small) > 0L) return(plot(x, what = curve_plot(term = small), level = level))
    if (length(x@names$effects) > 0L) return(plot(x, what = random_effects_plot(), level = level))
    stop_laplace(
      "not_available", "this version has no diagnostic plot for this model, and the model has no curve and no random effects to draw.",
      "`plot(f, what = prediction_plot(over = \"x\"))` draws its predictions along a variable `x`.", "`plot()`"
    )
  } else if (what@name == "curve_plot") {
    curves <- c(x@names$smooths, x@names$bends)
    if (is.null(what@values$term) && length(curves) == 0L) {
      stop_laplace(
        "not_applicable", "the model has no curve to draw: no term is a `s()`, `te()`, `seg()`, `jump()` or `jseg()`.",
        if (length(x@names$effects) > 0L) "Write `plot(f, what = random_effects_plot())` for the effects of the groups.", "`plot()`"
      )
    }
    large <- Filter(function(curve) length(curve$variables) > 2L, curves[what@values$term %||% names(curves)])
    if (length(large) > 0L) {
      stop_laplace(
        "not_available", paste0("`", names(large)[1L], "` has ", length(large[[1L]]$variables), " variables, and a plot shows at most two."),
        "Take its numbers from `term_curve()`, or name the terms to draw: `what = curve_plot(term = ...)`.", "`plot()`"
      )
    }
    names <- what@values$term %||% names(curves)
    # a curve whose break-points depend on other variables is drawn only when it is named
    if (is.null(what@values$term)) {
      simple <- names[vapply(curves, function(curve) length(curve$others) == 0L, TRUE)]
      names <- if (length(simple) > 0L) simple else names[1L]
    }
    data <- if (!isTRUE(x@data$without_rows)) x@data$columns
    residual <- if (what@values$partial_residuals) lapply(stats::setNames(names, names), function(name) partial_residuals_of(x, name, curves[[name]]))
    if (what@values$partial_residuals && all(vapply(residual, is.null, TRUE))) {
      stop_laplace(
        "not_available", "the curves of this model have no partial residuals in this version.",
        "Write `curve_plot()` for the curves alone.", "`plot()`"
      )
    }
    common <- vapply(names, function(name) has_common_positions(x, name, curves[[name]]), TRUE)
    if (what@values$band == "position" && !any(common)) {
      stop_laplace(
        "not_applicable", if (is.null(data)) {
          "`position_band()` needs the data, and the fit was made with `keep_data = FALSE`."
        } else {
          "no curve of the plot has break-points at positions that are the same for all the rows."
        }, "Write `curve_plot()` for the band from the standard errors.", "`position_band()`", "band"
      )
    }
    drawn <- lapply(names, function(name) {
      curve <- curves[[name]]
      columns <- data
      if (!is.null(columns) && !is.null(curve$parameter)) columns[[curve$variables]] <- argument_values(x, curve)
      breaks <- if (!is.null(data) && !is.null(x@names$bends[[name]]) && length(curve$others) == 0L) break_positions(x, name, level)
      numbers <- if (is.null(breaks)) {
        term_curve(x, term = name, level = level)
      } else {
        term_curve(x, term = name, newdata = stats::setNames(list(around(breaks$estimate, data[[curve$variables]])), curve$variables), level = level)
      }
      points <- residual[[name]]
      if (common[[name]]) {
        own <- centered_band(x, name, curve, numbers, level, what@values$band == "position")
        if (!is.null(points)) points$value <- points$value + own$estimate[1L] - numbers$estimate[1L]
        numbers[c("estimate", "lower", "upper")] <- own[c("estimate", "lower", "upper")]
      }
      draw_curves(numbers, name, curve, columns, scale_of_curve(x, name), what@values$separate_panels, breaks, points)
    })
    show_plot(join_plots(drawn))
  } else if (what@name == "series_plot") {
    show_plot(draw_series(x, what@values$series, level))
  } else if (what@name == "prediction_plot") {
    show_plot(draw_predictions(predictions_along(x, what@values, level), what@values$over))
  } else if (what@name == "residual_plot") {
    show_plot(draw_residuals(x, what@values$against, what@values$difference, level))
  } else if (what@name == "residual_fitted_plot") {
    show_plot(draw_residuals_fitted(x, level))
  } else if (what@name == "autocorrelation_plot") {
    show_plot(draw_autocorrelation(x, what@values$partial, what@values$squared, level))
  } else if (what@name == "response_plot") {
    show_plot(draw_response(x, what@values$swap_axes, level))
  } else if (what@name == "roc_plot") {
    show_plot(draw_roc(x, what@values$nsim))
  } else if (what@name == "simulation_plot") {
    show_plot(draw_simulations(x, what@values$nsim, what@values$difference))
  } else {
    numbers <- random_effects(x)
    half <- stats::qnorm((1 + level) / 2) * numbers$se
    numbers$lower <- numbers$estimate - half
    numbers$upper <- numbers$estimate + half
    show_plot(draw_effects(numbers, scale_of_curve(x, paste0(numbers$parameter[1L], ":"))))
  }
}

# The predictions of prediction_plot(): a data frame with the variables and the parameters, which columns make the lines,
# and what the other variables are held at, in words.
predictions_along <- function(f, values, level) {
  where <- "`plot()`"
  known <- f@data$learned$variables
  known <- known[setdiff(names(known), unlist(response_roles(f@model@response)))]
  for (nm in c(values$over, names(values$at))) {
    if (!(nm %in% names(known))) {
      near <- did_you_mean(nm, names(known))
      stop_laplace(
        "unknown_name", paste0("the model has no variable `", nm, "`."),
        if (length(known) == 0L) "Its formulas have no variable." else if (is.null(near)) paste0("Its variables are ", quoted(names(known)), ".") else paste0("Did you mean `", near, "`?"),
        where, "what"
      )
    }
  }
  typical <- function(nm) {
    v <- known[[nm]]
    if (!is.null(v$levels)) return(factor(v$levels[1L], levels = v$levels))
    if (v$kind == "TRUE and FALSE") return(FALSE)
    if (is.null(v$values)) {
      stop_laplace("not_available", paste0("`", nm, "` is a matrix, and the plot has no middle value for it."),
                   "Make the rows yourself and give them to `predict(newdata = )`.", where, "what")
    }
    v$values[2L]
  }
  if (values$observed) {
    q <- values$parameters
    drawn <- if (q@name == "parameter_values") q@values$names %||% "" else "mean"
    comparable <- if (q@name == "parameter_values") {
      has_response_scale(f) && !isTRUE(q@values$link_scale) && all(drawn == "mu")
    } else {
      q@name %in% c("moment_values", "quantile_values") && !is.null(response_roles(f@data$model@response)$y)
    }
    if (!comparable || isTRUE(f@data$without_rows)) {
      stop_laplace(
        "not_available", "`observed = TRUE` draws the responses only beside a value that they can be compared with, such as `mu` of a Gaussian distrib.",
        "Write `parameters = parameter_values(names = \"mu\")`, or `parameters = quantile_values()`.", where, "observed"
      )
    }
  }
  v <- known[[values$over]]
  along <- if (!is.null(v$levels)) {
    factor(v$levels, levels = v$levels)
  } else if (v$kind == "TRUE and FALSE") {
    c(FALSE, TRUE)
  } else if (is.null(v$values)) {
    typical(values$over)
  } else {
    seq(v$values[1L], v$values[3L], length.out = 100L)
  }
  others <- setdiff(names(known), c(values$over, names(values$at)))
  held <- stats::setNames(lapply(others, typical), others)
  grid <- expand.grid(c(stats::setNames(list(along), values$over), values$at, held), KEEP.OUT.ATTRS = FALSE, stringsAsFactors = FALSE)
  groupings <- character(0)
  walk_model(f@data$model, function(eq, paths) eq, function(tm, paths) {
    if (tm@kind == "random") groupings <<- c(groupings, all.vars(str2lang(tm@values$grouping)))
    tm
  }, function(b, paths) b)
  chosen <- any(groupings %in% c(values$over, names(values$at)))
  # the bands of several quantiles would cover each other
  bare <- values$parameters@name == "quantile_values"
  numbers <- predict(
    f, newdata = grid, what = values$parameters, effects = if (chosen) estimated_effects() else zero_effects(),
    interval = if (!bare) confidence_interval(level = level)
  )
  # what the title says; a grouping whose effects are zero has no value
  told <- setdiff(others, if (!chosen) groupings)
  list(
    numbers = cbind(grid, numbers), parameters = names(numbers)[seq(1L, length(numbers), if (bare) 1L else 4L)], lines = names(values$at)[lengths(values$at) > 1L],
    # numbers need the name of their variable, the levels of a factor do not
    legend = if (any(vapply(values$at, function(v) is.numeric(v) && length(v) > 1L, TRUE))) paste(names(values$at)[lengths(values$at) > 1L], collapse = ", "),
    draw_observed = values$observed, response = response_roles(f@data$model@response)$y,
    observed = observed_along(f, values$over, values$at, names(values$at)[lengths(values$at) > 1L], values$observed),
    held = c(
      sprintf("%s = %s", told, vapply(held[told], function(x) if (is.numeric(x)) format(x, digits = 3L) else as.character(x), "")),
      vapply(names(values$at)[lengths(values$at) == 1L], function(nm) paste(nm, "=", format(values$at[[nm]], digits = 3L)), "", USE.NAMES = FALSE),
      if (length(groupings) > 0L && !chosen) "random effects = 0"
    )
  )
}

# The look of every plot.
draw_theme <- function() {
  list(ggplot2::theme_bw(), ggplot2::theme(
    legend.position = "bottom", legend.key.size = ggplot2::unit(10, "pt"), legend.margin = ggplot2::margin(0, 4, 0, 4),
    legend.box.spacing = ggplot2::unit(4, "pt")
  ))
}
draw_blue <- "#1f5fa8"
draw_orange <- "#d9730d"

# The legend of a colour that changes with a number.
wide_legend <- function() {
  ggplot2::theme(
    legend.key.width = ggplot2::unit(1.1, "cm"), legend.key.height = ggplot2::unit(0.3, "cm"), legend.title = ggplot2::element_text(size = 9)
  )
}

plain_number <- function(x) ifelse(is.na(x), NA, format(x, scientific = FALSE, drop0trailing = TRUE, trim = TRUE))

# An estimate and its interval on the horizontal axis, at the height `y`.
draw_interval <- function(lower, estimate, upper, y) {
  known <- !is.na(lower) & !is.na(upper)
  list(
    if (any(known)) {
      ggplot2::annotate("segment", x = lower[known], xend = upper[known], y = y, yend = y, colour = draw_orange, linewidth = 1.1)
    },
    ggplot2::annotate("point", x = estimate, y = y, colour = draw_orange, size = 2.4)
  )
}

# Draws a plot and gives it back, as plot() does everywhere in the package.
show_plot <- function(p) {
  print(p)
  invisible(p)
}

join_plots <- function(drawn) if (length(drawn) == 1L) drawn[[1L]] else patchwork::wrap_plots(drawn)

# What a curve is added to: the parameter of its equation on the scale of the link, "log(sigma)".
scale_of_curve <- function(f, name) {
  found <- list(path = "", parameter = "", link = "")
  walk_model(f@data$model, function(eq, paths) {
    for (path in paths) {
      if (startsWith(name, paste0(path, ":")) && nchar(path) > nchar(found$path)) {
        found <<- list(path = path, parameter = eq@parameter, link = eq@link)
      }
    }
    eq
  }, function(tm, paths) tm, function(b, paths) b)
  # "logit link of P(Y <= k)"
  part <- regmatches(found$link, regexec("^([a-z_]+) link( of (.*))?", found$link))[[1L]]
  if (length(part) == 0L) return(if (nzchar(found$link)) gsub("`", "", found$link) else found$parameter)
  of <- if (nzchar(part[4L])) part[4L] else found$parameter
  switch(part[2L], identity = of, inverse = paste("1 /", of), inverse_sq = paste0("1 / ", of, "^2"), paste0(part[2L], "(", of, ")"))
}

# The positions of the break-points of a term with their intervals. An interval that cannot be computed is `NA`.
break_positions <- function(f, name, level) {
  b <- coef(f)
  own <- names(b)[startsWith(names(b), paste0(name, ":psi[")) & endsWith(names(b), ":(Intercept)")]
  if (length(own) == 0L) return(NULL)
  ends <- tryCatch(as.data.frame(confint(f, parm = own, level = level)), laplace_error = function(e) NULL)
  at <- match(own, ends$parameter)
  of <- function(end) if (is.null(ends)) rep(NA_real_, length(own)) else ends[[end]][at]
  data.frame(estimate = unname(b[own]), lower = of("lower"), upper = of("upper"))
}

# Where a curve with break-points is drawn: a grid, and both sides of each position.
around <- function(positions, values) {
  ends <- range(values)
  near <- 1e-9 * diff(ends)
  at <- c(seq(ends[1L], ends[2L], length.out = 200L), positions - near, positions + near)
  sort(at[at >= ends[1L] & at <= ends[2L]])
}

# Whether the library gives the centered curve of a term with break-points: one variable, and positions common to all the rows.
has_common_positions <- function(f, name, curve) {
  !isTRUE(f@data$without_rows) && !is.null(f@names$bends[[name]]) && length(curve$variables) == 1L && is.null(curve$parameter) &&
    length(curve$groupings) == 0L && length(curve$others) == 0L
}

# The curve of a term with break-points minus its mean over the rows of the fit, and its band, at the values of `numbers`.
centered_band <- function(f, name, curve, numbers, level, position) {
  key <- strsplit(names(f@names$terms)[match(name, f@names$terms)], "\r", fixed = TRUE)[[1L]]
  grid <- as.list(numbers[c(curve$variables, curve$by)])
  rows <- coefficient_rows(f)
  slope <- if (!is.null(curve$slope)) rows$term[match(curve$slope, rows$name)]
  # the term of the slope has the other columns of the equation too: at their means they add nothing to a centered curve
  if (!is.null(slope)) {
    n <- nrow(numbers)
    for (column in setdiff(names(Filter(is.numeric, f@data$columns)), names(grid))) {
      x <- f@data$columns[[column]]
      grid[[column]] <- if (is.matrix(x)) matrix(colMeans(x), n, ncol(x), byrow = TRUE) else rep(mean(x), n)
    }
  }
  kind <- if (!position) "standard_errors" else if (break_point_term(f@data$model, name)$fn == "seg") "likelihood_ratio" else "both_sides"
  out <- ask_fit(
    f, "term_band", equation = key[1L], terms = as.list(c(slope, key[2L])), grid = grid, kind = kind, level = level, data = f@data,
    where = "`plot()`"
  )$term_band
  why <- unique(out$note[nzchar(out$note)])
  if (length(why) > 0L) {
    warning(warningCondition(
      paste0("`plot()`: `", name, "` has no band at some values: ", plain_words(why[1L])), class = c("laplace_warning_interval", "laplace_warning"), call = NULL
    ))
  }
  out
}

# For each row, the curve plus the residual on its scale; `NULL` where there is none.
partial_residuals_of <- function(f, name, curve) {
  if (isTRUE(f@data$without_rows) || !is.null(curve$parameter) || length(curve$variables) > 1L || length(curve$others) > 0L) return(NULL)
  columns <- columns_of_rows(f)
  if (!is.null(curve$by) && !is.factor(columns[[curve$by]])) return(NULL)
  residual <- if (scale_of_curve(f, name) == "mu" && has_response_scale(f)) {
    as.numeric(columns[[response_roles(f@data$model@response)$y]]) - fitted(f, what = parameter_values(names = "mu"))[[1L]]
  } else {
    equation <- strsplit(names(f@names$terms)[match(name, f@names$terms)], "\r", fixed = TRUE)[[1L]][1L]
    tryCatch(ask_fit(f, "working_residuals", equation = equation, data = f@data)$working_residuals$residual, laplace_error = function(e) NULL)
  }
  if (is.null(residual)) return(NULL)
  at <- columns[c(curve$variables, curve$by)]
  out <- as.data.frame(at, optional = TRUE)
  out$value <- term_curve(f, term = name, newdata = at)$estimate + residual
  out[is.finite(out$value), ]
}

# Whether `mu` is a value that the response can be compared with.
has_response_scale <- function(f) {
  law <- f@data$model@distrib@name
  !is.null(response_roles(f@data$model@response)$y) && !(f@data$model@response@name %in% transformed_responses) &&
    law %in% names(univariate_laws) && !(law %in% c("lognormal1", "binomial", "betabinom"))
}

draw_curves <- function(part, name, curve, columns, scale, separate_panels, breaks = NULL, points = NULL) {
  v <- curve$variables
  by_level <- !is.null(curve$by) && is.factor(part[[curve$by]])
  seen <- if (!is.null(columns)) as.data.frame(columns[c(v, if (by_level) curve$by)], optional = TRUE)
  if (length(v) > 1L) {
    p <- ggplot2::ggplot(part, ggplot2::aes(x = .data[[v[1L]]], y = .data[[v[2L]]])) +
      ggplot2::geom_raster(ggplot2::aes(fill = .data$estimate), interpolate = TRUE) +
      ggplot2::geom_contour(ggplot2::aes(z = .data$estimate), colour = "grey20", linewidth = 0.25) +
      (if (!is.null(seen)) ggplot2::geom_point(data = seen, size = 0.4, alpha = 0.35)) +
      ggplot2::scale_x_continuous(expand = c(0, 0)) + ggplot2::scale_y_continuous(expand = c(0, 0)) +
      ggplot2::scale_fill_gradient2(low = draw_blue, mid = "white", high = "#b2182b", midpoint = 0) +
      ggplot2::labs(x = v[1L], y = v[2L], fill = paste("effect on", scale), title = name) + draw_theme() + wide_legend()
    return(p + if (by_level) ggplot2::facet_wrap(ggplot2::vars(.data[[curve$by]])))
  }
  if (by_level && !is.null(seen)) {
    # the curve of a group has nothing to say where the group has no values
    limits <- lapply(split(seen[[v]], as.character(seen[[curve$by]])), range)[as.character(part[[curve$by]])]
    part <- part[part[[v]] >= vapply(limits, `[`, 1, 1L) & part[[v]] <= vapply(limits, `[`, 1, 2L), ]
  }
  together <- by_level && !separate_panels
  # a jump is a gap in the line
  part$piece <- 0L
  if (!is.null(breaks)) {
    piece <- findInterval(part[[v]], sort(breaks$estimate))
    step <- diff(part$estimate)[diff(piece) > 0L]
    if (any(abs(step) > 1e-6 * diff(range(part$estimate)))) part$piece <- piece
  }
  p <- ggplot2::ggplot(part, ggplot2::aes(x = .data[[v]], y = .data$estimate)) +
    ggplot2::geom_hline(yintercept = 0, linetype = "dotted")
  if (!is.null(points)) {
    see <- min(0.6, max(0.1, 200 / nrow(points)))
    p <- p + if (together) {
      ggplot2::geom_point(ggplot2::aes(y = .data$value, colour = .data[[curve$by]]), data = points, size = 0.9, alpha = see, show.legend = FALSE)
    } else {
      ggplot2::geom_point(ggplot2::aes(y = .data$value), data = points, colour = "grey45", size = 0.9, alpha = see)
    }
  }
  if (!anyNA(part$lower)) {
    p <- p + if (together) {
      ggplot2::geom_ribbon(ggplot2::aes(ymin = .data$lower, ymax = .data$upper, fill = .data[[curve$by]]), alpha = 0.15)
    } else {
      ggplot2::geom_ribbon(ggplot2::aes(ymin = .data$lower, ymax = .data$upper), fill = draw_blue, alpha = 0.2)
    }
  }
  p <- p + if (together) {
    ggplot2::geom_line(ggplot2::aes(colour = .data[[curve$by]]), linewidth = 0.9)
  } else {
    ggplot2::geom_line(ggplot2::aes(group = .data$piece), colour = draw_blue, linewidth = 0.9)
  }
  if (!is.null(breaks)) {
    drawn <- range(part$estimate, part$lower, part$upper, points$value, na.rm = TRUE)
    p <- p + draw_interval(breaks$lower, breaks$estimate, breaks$upper, drawn[1L] - 0.06 * diff(drawn))
  }
  if (!is.null(seen)) {
    p <- p + ggplot2::geom_rug(
      if (together) ggplot2::aes(x = .data[[v]], colour = .data[[curve$by]]) else ggplot2::aes(x = .data[[v]]),
      data = seen, inherit.aes = FALSE, alpha = 0.3, show.legend = FALSE
    )
  }
  p <- p + ggplot2::labs(x = v, y = paste("effect on", scale), title = name) + draw_theme()
  if (!by_level) return(p)
  if (!together) return(p + ggplot2::facet_wrap(ggplot2::vars(.data[[curve$by]])))
  groups <- levels(part[[curve$by]])
  p + ggplot2::scale_colour_manual(values = colours_of(groups), name = NULL, aesthetics = c("colour", "fill"))
}

# Six colours that stay different for a reader who does not see all of them; more groups take them around the circle.
colours_of <- function(groups) {
  own <- c(draw_blue, "#d9730d", "#2a8c6a", "#a03c8c", "#b08a00", "#7a64d0")
  n <- length(groups)
  stats::setNames(if (n <= length(own)) own[seq_len(n)] else grDevices::hcl.colors(n, "Dark 3"), groups)
}

draw_predictions <- function(made, over) {
  grid <- made$numbers[seq_len(match(made$parameters[1L], names(made$numbers)) - 1L)]
  long <- do.call(rbind, lapply(made$parameters, function(nm) {
    of <- function(end) made$numbers[[paste0(nm, end)]] %||% NA_real_
    cbind(grid, parameter = nm, value = of(""), lower = of(".lower"), upper = of(".upper"))
  }))
  long$parameter <- factor(long$parameter, levels = made$parameters)
  if (is.logical(long[[over]])) long[[over]] <- factor(long[[over]])
  long$line <- if (length(made$lines) > 0L) interaction(long[made$lines], drop = TRUE, sep = ", ") else factor("")
  several <- nlevels(long$line) > 1L
  # a parameter that does not depend on the variables of the lines has one line, of no group
  shared <- vapply(split(long, long$parameter), function(d) {
    several && all(vapply(split(d$value, d$line, drop = TRUE), function(v) isTRUE(all.equal(v, d$value[d$line == d$line[1L]], tolerance = 1e-10)), TRUE))
  }, TRUE)
  long$shared <- shared[as.character(long$parameter)]
  long <- long[!long$shared | long$line == levels(long$line)[1L], ]
  # the line of a group has nothing to say where the group has no values
  seen <- made$observed
  if (!is.null(seen) && is.numeric(long[[over]]) && !is.null(seen$line)) {
    ends <- lapply(split(seen[[over]], seen$line), range)[as.character(long$line)]
    out <- function(k, x) vapply(seq_along(x), function(i) !is.null(ends[[i]]) && (if (k == 1L) x[i] < ends[[i]][1L] else x[i] > ends[[i]][2L]), TRUE)
    long <- long[long$shared | !(out(1L, long[[over]]) | out(2L, long[[over]])), ]
  }
  own <- long[!long$shared, ]
  one <- long[long$shared, ]
  colour <- if (several) ggplot2::aes(colour = .data$line)
  ends <- ggplot2::aes(ymin = .data$lower, ymax = .data$upper, group = .data$line)
  layers <- function(d, grouped, ink) {
    if (nrow(d) == 0L) return(NULL)
    interval <- !all(is.na(d$lower))
    fixed <- function(geom, ..., aes = NULL) if (grouped) geom(aes, data = d, ...) else geom(data = d, colour = ink, ...)
    if (is.factor(long[[over]])) {
      beside <- ggplot2::position_dodge(width = if (grouped) 0.4 else 0)
      list(
        if (interval) {
          if (grouped) {
            ggplot2::geom_linerange(ggplot2::aes(ymin = .data$lower, ymax = .data$upper, colour = .data$line), data = d, position = beside)
          } else {
            ggplot2::geom_linerange(ends, data = d, colour = ink)
          }
        },
        fixed(ggplot2::geom_point, size = 2, position = beside, aes = colour)
      )
    } else {
      list(
        if (interval) {
          if (grouped) {
            ggplot2::geom_ribbon(ggplot2::aes(ymin = .data$lower, ymax = .data$upper, fill = .data$line), data = d, alpha = 0.15)
          } else {
            ggplot2::geom_ribbon(ends, data = d, fill = ink, alpha = 0.2)
          }
        },
        fixed(ggplot2::geom_line, linewidth = 0.9, aes = colour)
      )
    }
  }
  ggplot2::ggplot(long, ggplot2::aes(x = .data[[over]], y = .data$value)) +
    (if (made$draw_observed) {
      points <- list(data = seen, size = 0.8, alpha = min(0.6, max(0.1, 200 / nrow(seen))), show.legend = FALSE)
      by_line <- several && !is.null(seen$line)
      if (!by_line) points$colour <- "grey45"
      if (is.factor(long[[over]])) points$position <- ggplot2::position_jitter(width = 0.12, height = 0, seed = 1L)
      do.call(ggplot2::geom_point, c(list(if (by_line) ggplot2::aes(y = .data$y, colour = .data$line) else ggplot2::aes(y = .data$y)), points))
    }) +
    layers(own, several, draw_blue) + layers(one, FALSE, "grey25") +
    (if (several) ggplot2::scale_colour_manual(values = colours_of(levels(long$line)), name = made$legend, aesthetics = c("colour", "fill"))) +
    ggplot2::facet_wrap(ggplot2::vars(.data$parameter), scales = "free_y") +
    ggplot2::labs(
      x = over, y = if (made$draw_observed) made$response else "prediction",
      subtitle = if (length(made$held) > 0L) paste(strwrap(paste(made$held, collapse = ", "), width = 90L), collapse = "\n")
    ) + draw_theme()
}

# The rows that the lines of prediction_plot() speak of: the variable, the response, and the line of each row when the lines are groups.
observed_along <- function(f, over, at, lines, response) {
  if (isTRUE(f@data$without_rows)) return(NULL)
  columns <- lapply(stats::setNames(nm = c(over, names(at))), function(nm) variable_of_rows(f, nm))
  out <- stats::setNames(data.frame(columns[[over]]), over)
  if (response) out$y <- as.numeric(columns_of_rows(f)[[response_roles(f@data$model@response)$y]])
  groups <- Filter(function(nm) is.factor(columns[[nm]]), names(at))
  keep <- Reduce(`&`, lapply(groups, function(nm) as.character(columns[[nm]]) %in% as.character(at[[nm]])), rep(TRUE, nrow(out)))
  if (length(lines) > 0L && all(lines %in% groups)) {
    values <- expand.grid(lapply(at[lines], as.character), KEEP.OUT.ATTRS = FALSE, stringsAsFactors = FALSE)
    text <- function(d) do.call(paste, c(unname(lapply(d[lines], as.character)), sep = ", "))
    out$line <- factor(text(columns), levels = text(values))
  } else if (length(lines) == 0L && length(groups) > 0L) {
    out$line <- factor("")
  }
  out[keep, , drop = FALSE]
}

draw_effects <- function(numbers, scale) {
  several <- function(nm) length(unique(numbers[[nm]])) > 1L
  numbers$panel <- paste0(
    numbers$column, if (several("parameter")) paste0(", ", numbers$parameter), if (several("grouping")) paste0(", ", numbers$grouping)
  )
  numbers$panel <- factor(numbers$panel, levels = unique(numbers$panel))
  # the names of many levels cannot be read
  largest <- max(table(numbers$panel))
  many <- largest > 50L
  # each panel has its own order of the levels
  numbers <- numbers[order(numbers$panel, numbers$estimate), ]
  numbers$place <- paste(numbers$panel, numbers$level, sep = "\r")
  numbers$place <- factor(numbers$place, levels = numbers$place)
  ggplot2::ggplot(numbers, ggplot2::aes(x = .data$estimate, y = .data$place)) +
    ggplot2::geom_vline(xintercept = 0, linetype = "dotted") +
    ggplot2::geom_segment(ggplot2::aes(x = .data$lower, xend = .data$upper, yend = .data$place), colour = draw_blue, alpha = if (many) 0.25 else 0.5) +
    ggplot2::geom_point(colour = draw_blue, size = if (many) 0.5 else 1) +
    ggplot2::scale_y_discrete(
      labels = if (!many) function(x) sub("^.*\r", "", x), breaks = if (!many) ggplot2::waiver(), guide = ggplot2::guide_axis(check.overlap = TRUE)
    ) +
    ggplot2::facet_wrap(ggplot2::vars(.data$panel), scales = "free") +
    ggplot2::labs(
      x = if (several("parameter")) "effect" else paste("effect on", scale),
      y = if (!several("grouping")) paste0(numbers$grouping[1L], if (many) paste0(" (", largest, " levels)"))
    ) + draw_theme() + ggplot2::theme(panel.grid.major.y = ggplot2::element_blank())
}
