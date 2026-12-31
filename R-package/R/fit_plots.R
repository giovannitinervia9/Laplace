#' Select curve plots for a fitted model
#'
#' Builds a plot specification that draws smooth and break-point curves when passed to `what` of
#' \code{\link{plot.laplace_fit}}.
#'
#' Using values from \code{\link{term_curve}}, each one-variable `s()`, `te()`, `seg()`, `jump()`, or `jseg()` term is
#' drawn as a line with a dotted line at `0`, a rug of observed values (when `keep_data = TRUE`), and a confidence band
#' (omitted when `se` is `NA`).
#' Each two-variable curve is drawn as a raster map with contour lines.
#' A factor `by` produces one panel per level.
#'
#' @param term Character vector of curve term names, such as `"mu:s(age)"`, or `NULL`, which draws every curve of the
#'   model. Curves of more than two variables are refused when \code{\link{plot.laplace_fit}} draws the plot.
#'
#' @return A plot specification of class `laplace_plot`.
#' @seealso \code{\link{plot.laplace_fit}}, \code{\link{term_curve}}, \code{\link{effects_plot}},
#'   \code{\link{prediction_plot}}
#' @examples
#' curve_plot()
#' curve_plot(term = "mu:s(age)")
#' @export
curve_plot <- function(term = NULL) {
  exact_arguments("curve_plot")
  plot_class(name = "curve_plot", values = list(term = term))
}

#' Select random-effects plots for a fitted model
#'
#' Builds a plot specification that draws the estimated random effects of each grouping ordered from smallest to largest
#' with their confidence intervals when passed to `what` of \code{\link{plot.laplace_fit}}.
#'
#' Values and standard errors come from \code{\link{random_effects}}, with one panel for each combination of column,
#' parameter, and grouping.
#' Each interval is \eqn{\hat{u} \pm z_{(1 + \mathrm{level})/2}\,\mathrm{se}(\hat{u})}, where \eqn{\hat{u}} is the
#' estimated random effect and \eqn{z_q = \Phi^{-1}(q)} is the \eqn{q}-quantile of the standard normal distribution.
#'
#' @return A plot specification of class `laplace_plot`.
#' @seealso \code{\link{plot.laplace_fit}}, \code{\link{random_effects}}, \code{\link{curve_plot}},
#'   \code{\link{prediction_plot}}
#' @examples
#' effects_plot()
#' @export
effects_plot <- function() {
  exact_arguments("effects_plot")
  plot_class(name = "effects_plot", values = list())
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
#' Random effects of a grouping are set to `0` unless that grouping appears in `over` or `at`.
#' Matrix explanatory variables cannot be used in `over` or held at a typical value and are refused when
#' \code{\link{plot.laplace_fit}} draws the plot.
#'
#' @param over Name of the explanatory variable on the horizontal axis, such as `"age"`.
#' @param parameters Result of \code{\link{parameter_values}} that selects which parameters to draw and whether to use the
#'   equation scale, or of \code{\link{moment_values}} or \code{\link{quantile_values}}. Quantiles are drawn without an
#'   interval.
#' @param at Named list of fixed values for other explanatory variables, such as `list(sex = c("F", "M"), dose = 2)`,
#'   where variables with multiple values produce separate lines. Including `over` in `at` is refused.
#'
#' @return A plot specification of class `laplace_plot`.
#' @seealso \code{\link{plot.laplace_fit}}, \code{\link{parameter_values}}, \code{\link{predict.laplace_fit}},
#'   \code{\link{curve_plot}}, \code{\link{effects_plot}}
#' @examples
#' prediction_plot(over = "Time")
#' prediction_plot(
#'   over = "age",
#'   parameters = parameter_values(names = "mu"),
#'   at = list(sex = c("F", "M"))
#' )
#' @export
prediction_plot <- function(over, parameters = parameter_values(), at = list()) {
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
  plot_class(name = "prediction_plot", values = list(over = over, parameters = parameters, at = at))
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
#'   \item \code{\link{effects_plot}} draws group random effects.
#'   \item \code{\link{prediction_plot}} draws predicted parameters along one explanatory variable.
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
#' @param what Result of \code{\link{diagnostic_plot}}, \code{\link{curve_plot}}, \code{\link{effects_plot}},
#'   \code{\link{prediction_plot}}, \code{\link{residual_plot}}, \code{\link{residual_fitted_plot}},
#'   \code{\link{autocorrelation_plot}}, \code{\link{response_plot}}, \code{\link{roc_plot}}, or
#'   \code{\link{simulation_plot}}. `curve_plot()` requires a curve of one or two variables. `effects_plot()` requires a
#'   `random()` term.
#' @param level Probability level of the confidence intervals, of the bands in \code{\link{residual_plot}} and
#'   \code{\link{residual_fitted_plot}}, and of the
#'   dotted lines in \code{\link{autocorrelation_plot}}, strictly between `0` and `1`.
#'
#' @return The ggplot2 plot object, returned invisibly.
#' @seealso \code{\link{diagnostic_plot}}, \code{\link{curve_plot}}, \code{\link{effects_plot}},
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
#' plot(x = f, what = effects_plot())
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
    if (length(x@names$effects) > 0L) return(plot(x, what = effects_plot(), level = level))
    stop_laplace(
      "not_available", "this version has no diagnostic plot for this model, and the model has no curve and no random effects to draw.",
      "`plot(f, what = prediction_plot(over = \"x\"))` draws its predictions along a variable `x`.", "`plot()`"
    )
  } else if (what@name == "curve_plot") {
    curves <- c(x@names$smooths, x@names$bends)
    if (is.null(what@values$term) && length(curves) == 0L) {
      stop_laplace(
        "not_applicable", "the model has no curve to draw: no term is a `s()`, `te()`, `seg()`, `jump()` or `jseg()`.",
        if (length(x@names$effects) > 0L) "Write `plot(f, what = effects_plot())` for the effects of the groups.", "`plot()`"
      )
    }
    large <- Filter(function(curve) length(curve$variables) > 2L, curves[what@values$term %||% names(curves)])
    if (length(large) > 0L) {
      stop_laplace(
        "not_available", paste0("`", names(large)[1L], "` has ", length(large[[1L]]$variables), " variables, and a plot shows at most two."),
        "Take its numbers from `term_curve()`, or name the terms to draw: `what = curve_plot(term = ...)`.", "`plot()`"
      )
    }
    numbers <- term_curve(x, term = what@values$term, level = level)
    drawn <- lapply(unique(numbers$term), function(name) {
      columns <- if (!isTRUE(x@data$without_rows)) x@data$columns
      if (!is.null(columns) && !is.null(curves[[name]]$parameter)) columns[[curves[[name]]$variables]] <- argument_values(x, curves[[name]])
      draw_curves(numbers[numbers$term == name, ], name, curves[[name]], columns)
    })
    show_plot(join_plots(drawn))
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
    show_plot(draw_effects(numbers))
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
        if (is.null(near)) paste0("Its variables are ", quoted(names(known)), ".") else paste0("Did you mean `", near, "`?"),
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
    held = c(
      sprintf("%s = %s", told, vapply(held[told], function(x) if (is.numeric(x)) format(x, digits = 3L) else as.character(x), "")),
      sprintf("%s = %s", names(values$at), vapply(values$at, function(x) paste(format(x, digits = 3L, trim = TRUE), collapse = ", "), "")),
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

# Draws a plot and gives it back, as plot() does everywhere in the package.
show_plot <- function(p) {
  print(p)
  invisible(p)
}

join_plots <- function(drawn) if (length(drawn) == 1L) drawn[[1L]] else patchwork::wrap_plots(drawn)

draw_curves <- function(part, name, curve, columns) {
  v <- curve$variables
  by_level <- !is.null(curve$by) && is.factor(part[[curve$by]])
  p <- if (length(v) > 1L) {
    ggplot2::ggplot(part, ggplot2::aes(x = .data[[v[1L]]], y = .data[[v[2L]]])) +
      ggplot2::geom_raster(ggplot2::aes(fill = .data$estimate)) +
      ggplot2::geom_contour(ggplot2::aes(z = .data$estimate), colour = "grey20", linewidth = 0.25) +
      ggplot2::scale_fill_gradient2(low = draw_blue, mid = "white", high = "#b2182b", midpoint = 0) +
      ggplot2::labs(x = v[1L], y = v[2L], fill = NULL, title = name)
  } else {
    seen <- if (!is.null(columns)) as.data.frame(columns[c(v, if (by_level) curve$by)], optional = TRUE)
    ggplot2::ggplot(part, ggplot2::aes(x = .data[[v]], y = .data$estimate)) +
      if (!anyNA(part$lower)) ggplot2::geom_ribbon(ggplot2::aes(ymin = .data$lower, ymax = .data$upper), fill = draw_blue, alpha = 0.2)
  }
  if (length(v) == 1L) {
    p <- p + ggplot2::geom_hline(yintercept = 0, linetype = "dotted") + ggplot2::geom_line(colour = draw_blue, linewidth = 0.9) +
      if (!is.null(seen)) ggplot2::geom_rug(ggplot2::aes(x = .data[[v]]), data = seen, inherit.aes = FALSE, alpha = 0.3)
    p <- p + ggplot2::labs(x = v, y = "added to the equation", title = name)
  }
  p + draw_theme() + if (by_level) ggplot2::facet_wrap(ggplot2::vars(.data[[curve$by]]))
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
  ends <- ggplot2::aes(ymin = .data$lower, ymax = .data$upper, group = .data$line)
  draw <- if (is.factor(long[[over]])) {
    beside <- ggplot2::position_dodge(width = if (several) 0.4 else 0)
    function(...) list(
      if (!all(is.na(long$lower))) ggplot2::geom_linerange(ends, position = beside, colour = "grey50"),
      ggplot2::geom_point(..., size = 2, position = beside)
    )
  } else {
    function(...) list(
      if (!all(is.na(long$lower))) ggplot2::geom_ribbon(ends, fill = "grey50", alpha = 0.2), ggplot2::geom_line(..., linewidth = 0.9)
    )
  }
  ggplot2::ggplot(long, ggplot2::aes(x = .data[[over]], y = .data$value)) +
    (if (several) draw(ggplot2::aes(colour = .data$line, group = .data$line)) else draw(colour = draw_blue)) +
    ggplot2::facet_wrap(ggplot2::vars(.data$parameter), scales = "free_y") +
    ggplot2::labs(
      x = over, y = NULL, colour = if (several) paste(made$lines, collapse = ", "),
      subtitle = if (length(made$held) > 0L) paste(strwrap(paste(made$held, collapse = ", "), width = 90L), collapse = "\n")
    ) + draw_theme()
}

draw_effects <- function(numbers) {
  several <- function(nm) length(unique(numbers[[nm]])) > 1L
  numbers$panel <- paste0(
    numbers$column, if (several("parameter")) paste0(", ", numbers$parameter), if (several("grouping")) paste0(", ", numbers$grouping)
  )
  numbers$panel <- factor(numbers$panel, levels = unique(numbers$panel))
  # each panel has its own order of the levels
  numbers <- numbers[order(numbers$panel, numbers$estimate), ]
  numbers$place <- paste(numbers$panel, numbers$level, sep = "\r")
  numbers$place <- factor(numbers$place, levels = numbers$place)
  ggplot2::ggplot(numbers, ggplot2::aes(x = .data$estimate, y = .data$place)) +
    ggplot2::geom_vline(xintercept = 0, linetype = "dotted") +
    ggplot2::geom_segment(ggplot2::aes(x = .data$lower, xend = .data$upper, yend = .data$place), colour = draw_blue, alpha = 0.5) +
    ggplot2::geom_point(colour = draw_blue, size = 1) +
    ggplot2::scale_y_discrete(labels = function(x) sub("^.*\r", "", x), guide = ggplot2::guide_axis(check.overlap = TRUE)) +
    ggplot2::facet_wrap(ggplot2::vars(.data$panel), scales = "free") +
    ggplot2::labs(
      x = if (several("parameter")) "effect" else paste("effect on", numbers$parameter[1L]),
      y = if (several("grouping")) NULL else numbers$grouping[1L]
    ) + draw_theme() + ggplot2::theme(panel.grid.major.y = ggplot2::element_blank())
}
