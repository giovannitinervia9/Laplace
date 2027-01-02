# The plots that need the residuals of a fit or responses drawn from it.

#' Plot the diagnostics of a fitted model
#'
#' Requests in `what` of \code{\link{plot.laplace_fit}} the figure that `plot()` draws by default. The figure shows how well
#' the fitted model describes the response.
#'
#' The figure has four plots: \code{\link{simulation_plot}} and \code{\link{response_plot}} for the response, and
#' \code{\link{residual_plot}} and \code{\link{residual_fitted_plot}} for the quantile residuals. Each of them can be drawn
#' by itself with its own arguments. For a response of 0 and 1, the figure has \code{\link{simulation_plot}} and
#' \code{\link{roc_plot}}. For ordered categories it has no \code{\link{response_plot}}. That plot draws one panel for each
#' category but the last. For \code{\link{mixture_distrib}} it has no \code{\link{response_plot}} either,
#' because the median of a mixture can lie between its components, far from every response. For several
#' responses the figure is one plot, the \code{\link{residual_plot}} of all of them. When it is not
#' available, the figure is their \code{\link{simulation_plot}}. When each row of a
#' \code{\link{multinomial_distrib}} is one choice, the figure is their \code{\link{response_plot}}.
#'
#' For a model with \code{\link{gas}} or \code{\link{hidden_markov_distrib}}, the figure also has
#' \code{\link{autocorrelation_plot}}, which shows whether the residuals still depend on the earlier ones.
#'
#' A plot that is not available for the model is left out. A line below the figure names it. When none of these plots is
#' available, the curves of one or two variables are drawn as in \code{\link{curve_plot}}, or the random effects of the
#' model as in \code{\link{random_effects_plot}}.
#'
#' @return A `laplace_plot` specification.
#' @seealso \code{\link{plot.laplace_fit}}, \code{\link{simulation_plot}}, \code{\link{response_plot}},
#'   \code{\link{residual_plot}}, \code{\link{residual_fitted_plot}}
#' @examples
#' diagnostic_plot()
#' @export
diagnostic_plot <- function() {
  exact_arguments("diagnostic_plot")
  plot_class(name = "diagnostic_plot", values = list())
}

one_response_only <- function(f, name) {
  if (has_several_responses(f@data$model@distrib)) {
    stop_laplace("not_available", paste0("`", name, "` draws one response, and this model has several."), where = "`plot()`")
  }
}

# The figure, or `NULL` when none of its plots is available.
draw_diagnostics <- function(f, level) {
  # several responses: one graph for all of them, and their densities when the distrib has no residuals
  if (has_several_responses(f@data$model@distrib)) {
    none <- function(e) NULL
    # the residuals of one choice in each row are mostly random numbers
    if (is_one_choice(f)) return(tryCatch(draw_choices(f, FALSE, level), laplace_error = none))
    p <- tryCatch(draw_residuals(f, NULL, TRUE, level), laplace_error = none)
    if (!is.null(p)) return(p)
    p <- tryCatch(draw_simulations(f, NULL, FALSE), laplace_error = none)
    return(if (!is.null(p)) p + patchwork::plot_annotation(caption = "not available for this model: residual_plot()"))
  }
  # the panels share the residuals, which take most of the time in a large model of counts
  known <- NULL
  r <- function() {
    if (is.null(known)) known <<- residuals(f)$residual
    known
  }
  drawn <- list(
    `simulation_plot()` = function() draw_simulations(f, NULL, FALSE), `response_plot()` = function() draw_response(f, FALSE),
    `residual_plot()` = function() draw_residuals(f, NULL, TRUE, level, r()), `residual_fitted_plot()` = function() draw_residuals_fitted(f, level, r())
  )
  # the residuals of a response of 0 and 1 are mostly random numbers
  law <- base_law(f@data$model@distrib)@name
  if (law == "bernoulli") drawn <- c(drawn[1L], `roc_plot()` = function() draw_roc(f, 20))
  # response_plot() has as many panels as categories without one: only when it is asked for
  # and the median of a mixture lies between its components, where there can be no response
  if (law == "ordinal" || f@data$model@distrib@name == "mixture") drawn <- drawn[-2L]
  if (!is.null(own_series(f))) drawn <- c(drawn, `autocorrelation_plot()` = function() draw_autocorrelation(f, FALSE, FALSE, level, r()))
  drawn <- lapply(drawn, function(draw) tryCatch(draw(), laplace_error = identity))
  refused <- vapply(drawn, inherits, TRUE, what = "laplace_error")
  if (all(refused)) return(NULL)
  p <- join_plots(unname(drawn[!refused]))
  left <- if (any(refused)) paste("not available for this model:", paste(names(drawn)[refused], collapse = ", "))
  if (is.null(left)) p else if (sum(!refused) == 1L) p + ggplot2::labs(caption = left) else p + patchwork::plot_annotation(caption = left)
}

#' Plot the residuals
#'
#' Requests a plot of the quantile residuals in `what` of \code{\link{plot.laplace_fit}}.
#'
#' Without `against`, the plot is a worm plot of the residuals from \code{\link{quantile_residuals}}. The residuals are
#' sorted. Each point is the difference between a residual and the standard Gaussian quantile that it should be close to.
#' When the model is right, the points lie around `0`, most of them in a shaded band.
#' \itemize{
#'   \item Points that are all above or all below `0` show a wrong location.
#'   \item A sloping line shows a wrong spread.
#'   \item A U shape shows a wrong skewness.
#'   \item An S shape shows tails that are too light or too heavy.
#' }
#' With `difference = FALSE`, the plot is the normal quantile-quantile plot of the same residuals.
#'
#' With random effects and very few observations in each level, the residuals spread a little less than a standard Gaussian
#' also when the model is right. More points then lie outside the band.
#'
#' The shaded band has pointwise coverage probability `level` from \code{\link{plot.laplace_fit}} when the model is
#' correctly specified and the estimates are close to the true values. Consider the \eqn{i}-th smallest of \eqn{n} residuals.
#' Let \eqn{\Phi} be the standard Gaussian distribution function, and let \eqn{q_p} be the \eqn{p}-quantile of the beta
#' distribution with parameters \eqn{i} and \eqn{n + 1 - i}. The endpoints for the residual are
#' \eqn{\Phi^{-1}\bigl(q_{(1 - \mathrm{level}) / 2}\bigr)} and \eqn{\Phi^{-1}\bigl(q_{(1 + \mathrm{level}) / 2}\bigr)}.
#'
#' For several responses, the plot has one line for each response and one line named `joint`, all in the same plot. The line
#' of a response shows whether the model is right for that response alone. The line `joint` shows whether it is right for the
#' whole row, with the correlations. Let \eqn{y} be the \eqn{D} responses of a row, \eqn{\mu} their fitted locations and
#' \eqn{\Sigma} their fitted covariance matrix, or the scale matrix of a Student t distrib. The squared distance of the row
#' from its location is
#' \deqn{d^2 = (y - \mu)^\top \Sigma^{-1} (y - \mu).}
#' When the model is right, \eqn{d^2} has a chi-squared distribution with \eqn{D} degrees of freedom for a Gaussian distrib.
#' For a Student t distrib with \eqn{\nu} degrees of freedom, \eqn{d^2 / D} has an F distribution with \eqn{D} and \eqn{\nu}
#' degrees of freedom. Let \eqn{G} be the distribution function of \eqn{d^2}. The joint residual is
#' \eqn{\Phi^{-1}\bigl(G(d^2)\bigr)}. It is large for a row that is far from what the model expects, and very negative for a
#' row that is closer than it should be.
#'
#' For \code{\link{multinomial_distrib}} and \code{\link{dirichlet_distrib}}, the plot has one line for each category, whose
#' distribution alone is binomial or beta, and the line `joint`. For category \eqn{k}, let \eqn{y_k} be its observed value
#' and \eqn{m_k} its fitted mean. Here \eqn{d^2 = \sum_k (y_k - m_k)^2 / m_k}. \eqn{G} is estimated from rows simulated from
#' the fitted model.
#'
#' For example, take two standardized Gaussian responses with correlation `0.8`. The row \eqn{(1.5, 1.5)} has \eqn{d^2 = 2.5}
#' and joint residual `0.56`, which is common. The row \eqn{(1.5, -1.5)} has \eqn{d^2 = 22.5} and joint residual `4.21`,
#' although each of its values is common alone: the two responses go in opposite directions, against their correlation. When
#' only the line `joint` leaves the band, the responses are right one by one, and the correlations or the common tails are
#' wrong.
#'
#' For several responses, the band is wider, because it holds all the lines together with probability about `level`. A
#' response whose line leaves the band has a colour and its name in the legend. At most three responses get a colour, those
#' that go farthest beyond the band. A line below the plot names the others. The remaining responses are grey. With more
#' than 150 rows, the lines are drawn at some of the sorted residuals only.
#'
#' With `against`, the residuals are plotted against one variable of the model, where they should have mean `0` and
#' constant spread.
#'
#' @param against The name of a variable of the model in quotes, such as `"age"`, or `NULL`. If `NULL` (the default), a
#'   worm plot is drawn. Matrix variables and models with several responses are refused when \code{\link{plot.laplace_fit}}
#'   draws the plot.
#' @param difference If `TRUE` (the default), the vertical axis of the plot without `against` is the difference between the
#'   residual and the Gaussian quantile. If `FALSE`, it is the residual itself. With `against` it has no effect.
#'
#' @return A `laplace_plot` specification.
#' @seealso \code{\link{plot.laplace_fit}}, \code{\link{residuals.laplace_fit}}, \code{\link{residual_fitted_plot}},
#'   \code{\link{autocorrelation_plot}}, \code{\link{simulation_plot}}
#' @examples
#' residual_plot()
#' residual_plot(difference = FALSE)
#' residual_plot(against = "Time")
#' @export
residual_plot <- function(against = NULL, difference = TRUE) {
  exact_arguments("residual_plot")
  if (!is.null(against) && (!is.character(against) || length(against) != 1L || is.na(against))) {
    stop_laplace(
      "invalid_value", "`against` must be the name of one variable, such as `\"age\"`.", where = "`residual_plot()`", argument = "against"
    )
  }
  plot_class(name = "residual_plot", values = list(against = against, difference = check_flag(difference, "difference", "`residual_plot()`")))
}

#' Plot the residuals against the fitted value
#'
#' Requests a plot in `what` of \code{\link{plot.laplace_fit}} that shows at which fitted values the model fails to describe
#' the response.
#'
#' Each point is the quantile residual of one observation against its fitted value. The fitted value is the one of
#' \code{\link{response_plot}}. For ordered categories the fitted value is the fitted mean category: the mean of the numbers
#' 1, 2, 3 and so on of the categories, with their fitted probabilities as weights.
#'
#' The observations are divided into ten groups of similar size in the order of the fitted value. Three lines join the 5, 50
#' and 95 per cent quantiles of the residuals of the groups. There are fewer groups when there are fewer than 100
#' observations. Observations with the same fitted value stay in one group. There can then be fewer groups, of different
#' sizes. With fewer than 40 observations, or when all fitted values are equal, only the points are drawn.
#'
#' Each line has a grey band. When the model is right, the line lies in its band at each group with probability `level` from
#' \code{\link{plot.laplace_fit}}. The middle line outside its band shows a wrong location at those fitted values. The outer
#' lines too close to each other or too far apart show a wrong spread. Only one outer line outside its band shows a wrong
#' skewness.
#'
#' @return A `laplace_plot` specification.
#' @seealso \code{\link{plot.laplace_fit}}, \code{\link{residual_plot}}, \code{\link{response_plot}}
#' @examples
#' residual_fitted_plot()
#' @export
residual_fitted_plot <- function() {
  exact_arguments("residual_fitted_plot")
  plot_class(name = "residual_fitted_plot", values = list())
}

#' Plot the autocorrelation of the residuals
#'
#' Requests a plot of the autocorrelations of the quantile residuals in `what` of \code{\link{plot.laplace_fit}}.
#'
#' Let \eqn{e_t} be the quantile residual at time \eqn{t} of a series, or its square when `squared = TRUE`. Let
#' \eqn{\bar{e}} be the mean of \eqn{e_t} over all rows, and let \eqn{r_t = e_t - \bar{e}}. The autocorrelation at lag
#' \eqn{h} is \eqn{\sum r_t r_{t + h} / \sum r_t^2}, where the sums run over all series and no product joins two series.
#' Partial autocorrelations are computed from these autocorrelations by the Durbin-Levinson recursion.
#'
#' If the model describes the series, the residuals are independent, and all the autocorrelations together lie inside the
#' grey band with probability about `level` from \code{\link{plot.laplace_fit}}. A bar outside the band shows a dependence
#' on the earlier values that the model does not describe. Let \eqn{n} be the number of residuals and \eqn{m} the number of
#' lags in the plot. Let \eqn{z_p} be the \eqn{p}-quantile of the standard Gaussian distribution, and let
#' \eqn{c = z_{(1 + \mathrm{level}^{1 / m}) / 2} / \sqrt{n}}. The band goes from \eqn{-c} to \eqn{c}. With short series,
#' the band is wider than necessary at the long lags.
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
#' For a continuous response, the plot draws the density of the observed response over the density of each simulated
#' response. The densities are kernel estimates. They are corrected at the smallest and at the largest value that the
#' response can have, where they would otherwise be too low.
#'
#' With \code{\link{adjusted_distrib}} over a continuous distrib, the plot has two panels. The left panel has one point for
#' each value in `at`: the proportion of observations equal to it, over the distribution of the same proportion in the
#' simulated responses. The right panel draws the densities of all other values.
#'
#' For several continuous responses, there is one panel of densities for each response.
#'
#' For a response of whole numbers or ordered categories, each point is the number of observations that have one value of
#' the response. The grey column behind the point is the distribution of the same number in the simulated responses. It is
#' darkest at the number that occurs most often, so shades are compared within one column. When the response has more than
#' 30 values, neighbouring values are joined in at most 30 groups. The groups of small values are narrow and those of large
#' values are wide, and the horizontal axis has a square root scale, so that a few large numbers do not hide the small ones.
#'
#' For a response of 0 and 1, the observations are divided into at most ten groups of similar size, in the order of their
#' fitted probability of 1. Each point is the proportion of 1 in one group, at the mean fitted probability of the group. The
#' grey column is the distribution of the same proportion in the simulated responses. For a probability \eqn{p}, both axes use
#' the scale \eqn{\arcsin(\sqrt{p})}, which spreads out the values near `0` and `1`.
#'
#' The simulated responses have new random effects, as with \code{\link{simulated_effects}}. The fitted probabilities of a
#' model with random effects are then averages over the distribution of the random effects. In a model for a response of 0
#' and 1 with \code{\link{gas}} or \code{\link{hidden_markov_distrib}}, each observation is drawn given the earlier
#' observations of its series and the estimated random effects.
#'
#' For a censored response, let \eqn{Y} be the response before censoring. For a value \eqn{t}, the plot draws \eqn{P(Y > t)}
#' against \eqn{t}. The observed curve is the estimate of Turnbull (1976) from what is known of each observation: its
#' value, a limit on one side, or an interval, each with its own limits. When all limits are on the right, it is the
#' Kaplan-Meier estimate. The curve is not drawn where the data say nothing, such as below all limits on the left. The
#' simulated curves are the proportions of simulated responses larger than \eqn{t}, without censoring. When the limits
#' depend on explanatory variables that also change the response, the observed curve can leave the simulated ones although
#' the model is right.
#'
#' With `entry` or `exit`, the simulated response of each observation lies between them, as the observed one does. Such a
#' response is refused in a model with random effects when \code{\link{plot.laplace_fit}} draws the plot.
#'
#' A point or a curve outside the simulated ones shows where the model fails to describe the response.
#' \code{\link{multinomial_distrib}}, \code{\link{dirichlet_distrib}} and copulas with a censored response are refused when
#' \code{\link{plot.laplace_fit}} draws the plot.
#'
#' @param nsim A whole number of at least `1` for the number of simulated responses, or `NULL`. If `NULL` (the default), a
#'   continuous response has `20`, and the proportions of the values in `at` have `100`. The other responses have `1000`
#'   with up to 2000 observations, and fewer with more observations, but at least `20`.
#' @param difference If `TRUE`, the vertical axis is the difference from the mean of the simulated responses: the mean density
#'   at each value, the mean number of observations, or the mean proportion of 1. With many observations the differences show
#'   what the values hide. If `FALSE` (the default), the vertical axis is the density, the number or the proportion itself.
#'
#' @return A `laplace_plot` specification.
#' @references
#' Turnbull, B. W. (1976). The empirical distribution function with arbitrarily grouped, censored and truncated data.
#' *Journal of the Royal Statistical Society Series B: Statistical Methodology*, 38(3), 290--295.
#' \doi{10.1111/j.2517-6161.1976.tb01597.x}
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

#' Plot the response against its fitted value
#'
#' Requests a plot in `what` of \code{\link{plot.laplace_fit}} that compares each observed response with the value that the
#' fitted model gives to the same observation.
#'
#' The fitted value is the estimated median of the response for a continuous response and the estimated mean for a response
#' of whole numbers, both given the random effects at their estimates. Each point is one observation. The dotted line marks
#' equal values. With `swap_axes = FALSE`, a point above the line has a response larger than its fitted value. For whole
#' numbers both axes use a square root scale, which spreads out the small values.
#'
#' For a response of 0 and 1, the plot is the one of \code{\link{simulation_plot}}: the proportion of 1 in groups of
#' observations against their fitted probability.
#'
#' When the model is right, the points at each fitted value lie on both sides of the line. This does not hold at each
#' observed value, because the largest responses are partly large by chance. Most of them are larger than their fitted
#' values also when the model is right. With `swap_axes = TRUE` these responses are at the right end of the plot and below
#' the line.
#'
#' For a censored response the plot shows what is known of each observation:
#' \itemize{
#'   \item a point is an exact value;
#'   \item a triangle that points up is a right-censored response, larger than the drawn value;
#'   \item a triangle that points down is a left-censored response, smaller than the drawn value;
#'   \item a vertical segment is an interval-censored response, from the lower to the upper end of its interval.
#' }
#' With `swap_axes = TRUE` the signs \code{>} and \code{<} take the place of the two triangles, and the segments are
#' horizontal. The fitted value is that of the response before censoring. A triangle that points down and lies above the
#' line, a triangle that points up and lies below it, and a segment that crosses it do not say on which side the response
#' is. With many censored responses the two sides of the line can therefore have different numbers of observations when the
#' model is right. \code{\link{simulation_plot}} and \code{\link{residual_plot}} take the censoring into account.
#'
#' For ordered categories, there is one panel for each category but the last. Its title, such as `rating > 2`, says which
#' observations are counted: those in a category above the one named. The panel is the plot for a response of 0 and 1 that
#' is 1 for these observations. The dotted line marks equal values. Points on a line steeper than the simulated proportions
#' show an effect of the explanatory variables that is larger at this category than in the model. Points on a flatter line
#' show a smaller effect.
#'
#' For \code{\link{multinomial_distrib}}, the plot has one line for each category. The rows are divided into at most ten
#' groups of similar size, in the order of the fitted probability of the category: group 1 has the lowest probabilities and
#' group 10 the highest. Each point compares the number of observations of the category in one group with the number that
#' the model expects there. Let \eqn{O} be the observed number, and let \eqn{N_i} and \eqn{p_i} be the total and the fitted
#' probability of row \eqn{i} of the group. The vertical axis is
#' \deqn{\frac{O - \sum_i N_i p_i}{\sqrt{\sum_i N_i p_i (1 - p_i)}}.}
#' With random effects, the expected number and its standard deviation are those of 200 simulated responses with new random
#' effects. There are fewer groups when the category would have fewer than about five expected observations in a group.
#'
#' The band holds all the points together with probability about `level` from \code{\link{plot.laplace_fit}} when the model is
#' right. A category whose line leaves the band has a colour and its name in the legend. At most three categories get a
#' colour. A line below the plot names the others. A line that goes from one side of `0` to the other shows an effect of
#' the explanatory variables on that category that the model does not describe.
#'
#' Other responses with several columns, and responses with `entry` or `exit`, are refused when
#' \code{\link{plot.laplace_fit}} draws the plot.
#'
#' @param swap_axes If `FALSE` (the default), the observed response is on the vertical axis. If `TRUE`, it is on the
#'   horizontal axis, and a point above the line has a fitted value larger than its response.
#'
#' @return A `laplace_plot` specification.
#' @seealso \code{\link{plot.laplace_fit}}, \code{\link{fitted.laplace_fit}}, \code{\link{simulation_plot}},
#'   \code{\link{residual_plot}}
#' @examples
#' response_plot()
#' response_plot(swap_axes = TRUE)
#' @export
response_plot <- function(swap_axes = FALSE) {
  exact_arguments("response_plot")
  plot_class(name = "response_plot", values = list(swap_axes = check_flag(swap_axes, "swap_axes", "`response_plot()`")))
}

#' Plot the ROC curve of a response of 0 and 1
#'
#' Requests a plot in `what` of \code{\link{plot.laplace_fit}} that shows how well the fitted probabilities separate the
#' observations with response 1 from those with response 0.
#'
#' Each point of a curve belongs to one threshold for the fitted probability. The true positive rate is the proportion of the
#' observations with response 1 whose probability is at least the threshold. The false positive rate is the same proportion
#' among the observations with response 0. The farther the curve lies above the dotted diagonal, the better the model
#' separates the two values. On the diagonal the probabilities say nothing about the response.
#'
#' The simulated curves use responses drawn from the fitted model with the same probabilities. When the observed curve lies
#' outside them, the model separates the two values worse or better than its own probabilities say, and something in it is
#' wrong.
#'
#' In a model with random effects, the probabilities have random effects `0` and the simulated responses have new random
#' effects, as in \code{\link{simulation_plot}}. The curve is then the one of new groups, while estimated effects, which come
#' from the same responses, would give a curve that is too good.
#'
#' The plot is refused for other responses when \code{\link{plot.laplace_fit}} draws it.
#'
#' @param nsim A whole number of at least `1` for the number of simulated responses.
#'
#' @return A `laplace_plot` specification.
#' @seealso \code{\link{plot.laplace_fit}}, \code{\link{simulation_plot}}, \code{\link{bernoulli_distrib}}
#' @examples
#' roc_plot()
#' @export
roc_plot <- function(nsim = 20) {
  exact_arguments("roc_plot")
  plot_class(name = "roc_plot", values = list(nsim = check_number(nsim, "nsim", "`roc_plot()`", lower = 1, whole = TRUE)))
}

draw_roc <- function(f, nsim) {
  y <- unlist(response_roles(f@data$model@response))
  if (length(y) != 1L || base_law(f@data$model@distrib)@name != "bernoulli") {
    stop_laplace("not_available", "`roc_plot()` draws a response of 0 and 1 in one column.", where = "`plot()`")
  }
  made <- probabilities_of(f, as.numeric(columns_of_rows(f)[[y]]))
  if (length(unique(made$observed)) < 2L) {
    stop_laplace("not_available", paste0("`", y, "` has only one value, and a ROC curve needs both 0 and 1."), where = "`plot()`")
  }
  from_high <- order(made$p, decreasing = TRUE)
  p <- signif(made$p[from_high], 10L)
  # one point for each distinct probability, the last row that has it, and not more than a plot can show
  last <- which(c(p[-1L] != p[-length(p)], TRUE))
  if (length(last) > 1000L) last <- last[unique(round(seq(1, length(last), length.out = 1000L)))]
  curve <- function(v, draw) {
    v <- v[from_high]
    data.frame(false = c(0, cumsum(v == 0)[last] / sum(v == 0)), true = c(0, cumsum(v == 1)[last] / sum(v == 1)), draw = draw)
  }
  simulated <- lapply(seq_len(nsim), function(k) curve(made$draw(1L)[, 1L], k))
  # a draw with one value has no curve
  simulated <- do.call(rbind, Filter(function(d) !anyNA(d$false) && !anyNA(d$true), simulated)) %||% curve(made$observed, 0L)[0L, ]
  ggplot2::ggplot(simulated, ggplot2::aes(x = .data$false, y = .data$true)) + ggplot2::geom_abline(linetype = "dotted") +
    ggplot2::geom_path(ggplot2::aes(group = .data$draw, colour = "simulated"), linewidth = 0.3) +
    ggplot2::geom_path(ggplot2::aes(colour = "observed"), data = curve(made$observed, 0L), linewidth = 0.9) +
    ggplot2::scale_colour_manual(values = c(observed = draw_blue, simulated = "grey60"), name = NULL) +
    ggplot2::coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +
    ggplot2::labs(x = "false positive rate", y = "true positive rate") + draw_theme()
}

draw_response <- function(f, swap_axes, level = 0.95) {
  roles <- response_roles(f@data$model@response)
  y <- roles$y
  law <- base_law(f@data$model@distrib)@name
  if (law == "multinomial") return(draw_choices(f, swap_axes, level))
  if (has_several_responses(f@data$model@distrib) || any(c("entry", "exit") %in% names(roles))) {
    stop_laplace("not_available", "`response_plot()` draws one response, without `entry` or `exit`.", where = "`plot()`")
  }
  if (is.null(y)) return(draw_censored_response(f, roles, swap_axes))
  observed <- as.numeric(columns_of_rows(f)[[y]])
  # coord_flip() exchanges the axes of everything that is drawn
  swap <- if (swap_axes) ggplot2::coord_flip()
  if (law == "ordinal") return(draw_category_shares(f, observed, y) + swap)
  if (law == "bernoulli") return(draw_simulated_shares(f, NULL, FALSE, observed, y) + swap)
  discrete <- univariate_laws[[law]]$discrete
  scale <- list(transform = "sqrt", breaks = square_root_breaks, minor_breaks = NULL)
  ggplot2::ggplot(data.frame(fitted = fitted_value(f, discrete), observed = observed), ggplot2::aes(x = .data$fitted, y = .data$observed)) +
    ggplot2::geom_abline(linetype = "dotted") +
    ggplot2::geom_point(colour = draw_blue, size = 1, alpha = min(0.6, max(0.1, 600 / length(observed)))) +
    (if (discrete) list(do.call(ggplot2::scale_x_continuous, scale), do.call(ggplot2::scale_y_continuous, scale))) +
    ggplot2::labs(x = if (discrete) "fitted mean" else "fitted median", y = y) + draw_theme() + swap
}

# The columns of the categories, as a matrix.
category_counts <- function(f) {
  roles <- response_roles(f@data$model@response)
  columns <- columns_of_rows(f)
  names <- unlist(roles[names(roles) == "y"], use.names = FALSE)
  matrix(as.numeric(unlist(columns[names])), ncol = length(names), dimnames = list(NULL, names))
}

is_one_choice <- function(f) {
  f@data$model@distrib@name == "multinomial" && !isTRUE(f@data$without_rows) && all(rowSums(category_counts(f)) == 1, na.rm = TRUE)
}

# Counts of categories without an order: for each category, the rows in at most ten groups by its fitted probability, and in each group
# the difference between the observed and the expected number over its standard deviation.
draw_choices <- function(f, swap_axes, level) {
  observed <- category_counts(f)
  effects <- length(f@names$effects) > 0L
  p <- as.matrix(if (effects) predict(f, what = category_values(), effects = zero_effects()) else fitted(f, what = category_values()))
  known <- !is.na(rowSums(observed)) & !is.na(rowSums(p))
  observed <- observed[known, , drop = FALSE]
  p <- p[known, , drop = FALSE]
  size <- rowSums(observed)
  # with random effects the rows of a level go together, and new effects are drawn for them
  drawn <- if (effects) array(as.matrix(simulate(f, nsim = 200))[known, ], c(nrow(p), ncol(p), 200L))
  lines <- do.call(rbind, lapply(seq_len(ncol(p)), function(k) {
    # each group expects at least five observations in the category and five out of it
    groups <- max(1, min(10, floor(min(sum(size * p[, k]), sum(size * (1 - p[, k]))) / 5)))
    group <- ceiling(rank(signif(p[, k], 10L)) * groups / nrow(p))
    group <- match(group, sort(unique(group)))
    groups <- max(group)
    total <- function(v) as.vector(rowsum(v, group))
    if (effects) {
      numbers <- rowsum(drawn[, k, ], group)
      expected <- rowMeans(numbers)
      spread <- apply(numbers, 1L, stats::sd)
    } else {
      expected <- total(size * p[, k])
      spread <- sqrt(total(size * p[, k] * (1 - p[, k])))
    }
    data.frame(
      group = (seq_len(groups) - 0.5) * 10 / groups + 0.5, difference = (total(observed[, k]) - expected) / spread, category = colnames(observed)[k]
    )
  }))
  end <- stats::qnorm((1 + level^(1 / nrow(lines))) / 2)
  beyond <- vapply(split(abs(lines$difference), factor(lines$category, colnames(observed))), max, 1)
  out <- names(sort(beyond[beyond > end], decreasing = TRUE))
  named <- utils::head(out, 3L)
  own <- lines$category %in% named
  layers <- function(rows, width, ...) {
    if (nrow(rows) == 0L) return(NULL)
    several <- rows[rows$category %in% rows$category[duplicated(rows$category)], ]
    list(if (nrow(several) > 0L) ggplot2::geom_line(..., data = several, linewidth = width), ggplot2::geom_point(..., data = rows, size = 1))
  }
  ggplot2::ggplot(lines, ggplot2::aes(x = .data$group, y = .data$difference, group = .data$category)) +
    ggplot2::annotate("rect", xmin = -Inf, xmax = Inf, ymin = -end, ymax = end, fill = "grey50", alpha = 0.2) +
    ggplot2::geom_hline(yintercept = 0, linetype = "dotted") + layers(lines[!own, ], 0.4, colour = "grey55") +
    layers(lines[own, ], 0.9, ggplot2::aes(colour = .data$category)) +
    (if (length(named) > 0L) ggplot2::scale_colour_manual(
      values = stats::setNames(c(draw_blue, "#d9730d", "#2a8c6a")[seq_along(named)], named), breaks = named, name = NULL
    )) +
    ggplot2::scale_x_continuous(breaks = 1:10, limits = c(0.5, 10.5), minor_breaks = NULL) +
    ggplot2::labs(
      x = "group of fitted probability", y = "standardized difference",
      caption = if (length(out) > 3L) paste("also outside the band:", paste(out[-(1:3)], collapse = ", "))
    ) + draw_theme() + (if (swap_axes) ggplot2::coord_flip())
}

# A censored response: a point for an exact value, a triangle that points to where the response is for one limit, a segment for two.
draw_censored_response <- function(f, roles, swap_axes) {
  known <- known_values(f, roles)
  law <- base_law(f@data$model@distrib)@name
  discrete <- univariate_laws[[law]]$discrete
  kinds <- c("exact", "right censored", "left censored", "interval censored")
  kind <- ifelse(known$lower == known$upper, 1L, ifelse(is.infinite(known$upper), 2L, ifelse(is.infinite(known$lower), 3L, 4L)))
  rows <- data.frame(
    fitted = fitted_value(f, discrete), lower = known$lower, upper = known$upper, kind = factor(kinds[kind], levels = kinds),
    observed = ifelse(kind == 3L, known$upper, known$lower)
  )
  points <- rows[kind != 4L, ]
  segments <- rows[kind == 4L, ]
  # with the axes exchanged a larger response is on the right: > and <
  shapes <- if (swap_axes) c(16, 62, 60) else c(16, 2, 6)
  censored <- if (swap_axes) 3.5 else 1.7
  alpha <- min(0.6, max(0.1, 600 / nrow(rows)))
  scale <- list(transform = "sqrt", breaks = square_root_breaks, minor_breaks = NULL)
  ggplot2::ggplot(rows, ggplot2::aes(x = .data$fitted, y = .data$observed)) +
    ggplot2::geom_abline(linetype = "dotted") +
    (if (nrow(segments) > 0L) list(
      ggplot2::geom_segment(
        ggplot2::aes(xend = .data$fitted, y = .data$lower, yend = .data$upper, linetype = .data$kind), data = segments, colour = draw_blue,
        linewidth = 0.4, alpha = alpha, key_glyph = if (swap_axes) "path" else "vline"
      ),
      ggplot2::scale_linetype_manual(values = stats::setNames("solid", kinds[4L]), name = NULL),
      ggplot2::guides(linetype = ggplot2::guide_legend(order = 2, override.aes = list(alpha = 1)))
    )) +
    (if (nrow(points) > 0L) list(
      ggplot2::geom_point(
        ggplot2::aes(shape = .data$kind), data = points, colour = draw_blue, size = ifelse(points$kind == "exact", 1, censored), alpha = alpha
      ),
      ggplot2::scale_shape_manual(values = stats::setNames(shapes, kinds[1:3]), name = NULL),
      ggplot2::guides(shape = ggplot2::guide_legend(order = 1, override.aes = list(size = censored, alpha = 1)))
    )) +
    (if (discrete) list(do.call(ggplot2::scale_x_continuous, scale), do.call(ggplot2::scale_y_continuous, scale))) +
    ggplot2::labs(x = if (discrete) "fitted mean" else "fitted median", y = roles$time %||% "Y") + draw_theme() +
    if (swap_axes) ggplot2::coord_flip()
}

# What is known of a censored response in each row: between `lower` and `upper`, which are equal for an exact value.
known_values <- function(f, roles) {
  columns <- lapply(roles, function(name) as.numeric(columns_of_rows(f)[[name]]))
  if (is.null(columns$time)) return(columns[c("lower", "upper")])
  seen <- columns$event == 1
  right <- f@data$model@response@name == "right_censored_response"
  list(lower = ifelse(seen | right, columns$time, -Inf), upper = ifelse(seen | !right, columns$time, Inf))
}

# The mean of whole numbers, whose median would put the points on a few values, else the median, which every distrib has.
fitted_value <- function(f, discrete) {
  if (discrete) fitted(f, what = moment_values())$mean else fitted(f, what = quantile_values(probabilities = 0.5))[[1L]]
}

draw_residuals_fitted <- function(f, level, r = residuals(f)$residual) {
  one_response_only(f, "residual_fitted_plot()")
  law <- base_law(f@data$model@distrib)@name
  ordinal <- law == "ordinal"
  discrete <- !ordinal && univariate_laws[[law]]$discrete
  # the categories are numbered from 1
  fitted <- if (ordinal) {
    p <- as.matrix(fitted(f, what = category_values()))
    as.vector(p %*% seq_len(ncol(p)))
  } else {
    fitted_value(f, discrete)
  }
  points <- data.frame(fitted = fitted, residual = r)
  p <- ggplot2::ggplot(points, ggplot2::aes(x = .data$fitted, y = .data$residual)) + ggplot2::labs(
    x = if (ordinal) "fitted mean category" else if (discrete) "fitted mean" else "fitted median", y = "quantile residual"
  ) + draw_theme() + if (discrete) ggplot2::scale_x_continuous(transform = "sqrt", breaks = square_root_breaks, minor_breaks = NULL)
  dots <- ggplot2::geom_point(colour = draw_blue, size = 1, alpha = min(0.35, max(0.05, 350 / length(r))))
  points <- points[!is.na(points$fitted) & !is.na(points$residual), ]
  n <- nrow(points)
  if (n < 40L) return(p + dots)
  k <- min(10L, n %/% 10L)
  # equal fitted values stay in one group: such groups have different sizes
  group <- match(ceiling(rank(signif(points$fitted, 10L)) * k / n), seq_len(k))
  group <- as.integer(factor(group))
  k <- max(group)
  if (k == 1L) return(p + dots)
  q <- c(0.05, 0.5, 0.95)
  lines <- data.frame(
    fitted = rep(as.vector(tapply(points$fitted, group, stats::median)), 3L),
    residual = as.vector(t(vapply(split(points$residual, group), stats::quantile, numeric(3L), probs = q))), quantile = rep(q, each = k)
  )
  # the quantile of a group of `size` residuals has about the distribution of one of its order statistics
  ends <- function(q, size) {
    end <- function(at) stats::qnorm(stats::qbeta(at, q * (size - 1) + 1, (1 - q) * (size - 1) + 1))
    data.frame(quantile = q, lower = end((1 - level) / 2), upper = end((1 + level) / 2))
  }
  size <- tabulate(group)
  band <- if (diff(range(size)) <= 1L) {
    ggplot2::geom_rect(
      ggplot2::aes(ymin = .data$lower, ymax = .data$upper), data = ends(q, n / k), xmin = -Inf, xmax = Inf, fill = "grey50", alpha = 0.2,
      inherit.aes = FALSE
    )
  } else {
    # the first and the last group reach the ends of the points
    at <- c(min(points$fitted), lines$fitted[seq_len(k)], max(points$fitted))
    bands <- cbind(fitted = rep(at, 3L), ends(rep(q, each = k + 2L), rep(size[c(1L, seq_len(k), k)], 3L)))
    ggplot2::geom_ribbon(
      ggplot2::aes(x = .data$fitted, ymin = .data$lower, ymax = .data$upper, group = .data$quantile), data = bands, fill = "grey50",
      alpha = 0.2, inherit.aes = FALSE
    )
  }
  p + band + dots + ggplot2::geom_line(ggplot2::aes(group = .data$quantile), data = lines, colour = draw_blue, linewidth = 0.9)
}

# 0, 1, 2, 5, 10, 20, ... without those that would be written over each other.
square_root_breaks <- function(range) {
  top <- max(range)
  at <- c(outer(c(1, 2, 5), 10^(0:max(0, ceiling(log10(max(top, 1)))))), 0)
  at <- sort(at[at <= top], decreasing = TRUE)
  kept <- numeric(0)
  for (a in at) if (length(kept) == 0L || sqrt(min(kept)) - sqrt(a) > 0.035 * sqrt(top)) kept <- c(kept, a)
  # a short range has too few of them
  if (sum(kept >= min(range)) < 3L) pretty(range, n = 4L) else rev(kept)
}

draw_residuals <- function(f, against, difference, level, r = residuals(f)$residual) {
  if (is.null(against) && has_several_responses(f@data$model@distrib)) return(draw_joint_residuals(residuals(f), difference, level))
  one_response_only(f, "residual_plot(against = ...)")
  if (is.null(against)) {
    numbers <- data.frame(residual = sort(r))
    i <- seq_len(nrow(numbers))
    n <- length(i)
    numbers$expected <- stats::qnorm(stats::ppoints(n, a = 0.5))
    numbers$lower <- stats::qnorm(stats::qbeta((1 - level) / 2, i, n + 1 - i))
    numbers$upper <- stats::qnorm(stats::qbeta((1 + level) / 2, i, n + 1 - i))
    if (difference) numbers[c("residual", "lower", "upper")] <- numbers[c("residual", "lower", "upper")] - numbers$expected
    return(
      ggplot2::ggplot(numbers, ggplot2::aes(x = .data$expected, y = .data$residual)) +
        ggplot2::geom_ribbon(ggplot2::aes(ymin = .data$lower, ymax = .data$upper), fill = "grey50", alpha = 0.2) +
        ggplot2::geom_abline(slope = if (difference) 0 else 1, intercept = 0, linetype = "dotted") +
        ggplot2::geom_point(colour = draw_blue, size = 1) +
        ggplot2::labs(x = "Gaussian quantile", y = if (difference) "deviation" else "quantile residual") + draw_theme()
    )
  }
  known <- names(f@data$learned$variables)
  x <- variable_of_rows(f, against)
  if (is.null(x) || is.matrix(x)) {
    near <- did_you_mean(against, known)
    stop_laplace(
      "unknown_name", paste0("the model has no variable `", against, "`."), if (!is.null(near)) paste0("Did you mean `", near, "`?"),
      "`plot()`", "what"
    )
  }
  numbers <- stats::setNames(data.frame(x, r), c(against, "residual"))
  p <- ggplot2::ggplot(numbers, ggplot2::aes(x = .data[[against]], y = .data$residual))
  p <- p + if (!is.factor(x)) ggplot2::geom_point(colour = draw_blue, size = 1) else ggplot2::geom_boxplot(colour = draw_blue)
  p + ggplot2::geom_hline(yintercept = 0, linetype = "dotted") + ggplot2::labs(x = against, y = "quantile residual") + draw_theme()
}

# The residuals of several responses: a line for each response and one for `joint`, in a band that holds all of them with
# probability `level`. The lines that leave it have a colour and a name.
draw_joint_residuals <- function(table, difference, level) {
  names(table) <- sub("^residual\\((.*)\\)$", "\\1", names(table))
  # rows with a count have no joint residual: its line is drawn when at least half of the rows have one
  if (!is.null(table$joint) && mean(!is.na(table$joint)) < 0.5) table$joint <- NULL
  n <- min(colSums(!is.na(table)))
  at <- ranks_of(n)
  tail <- tail_of_band(at, n, level^(1 / ncol(table)))
  band <- data.frame(expected = stats::qnorm((at - 0.5) / n))
  band$lower <- stats::qnorm(stats::qbeta(tail, at, n + 1 - at)) - band$expected
  band$upper <- stats::qnorm(stats::qbeta(tail, at, n + 1 - at, lower.tail = FALSE)) - band$expected
  lines <- do.call(rbind, lapply(names(table), function(name) {
    r <- sort(table[[name]])
    at <- ranks_of(length(r))
    expected <- stats::qnorm((at - 0.5) / length(r))
    data.frame(expected = expected, residual = r[at] - expected, line = name)
  }))
  # how far each line goes beyond the band, over the width of the band there
  end <- function(name) stats::approx(band$expected, band[[name]], lines$expected, rule = 2)$y
  beyond <- pmax(lines$residual - end("upper"), end("lower") - lines$residual) / (end("upper") - end("lower"))
  beyond <- vapply(split(beyond, factor(lines$line, names(table))), max, 1)
  out <- names(sort(beyond[beyond > 0 & names(beyond) != "joint"], decreasing = TRUE))
  named <- utils::head(out, 3L)
  colours <- c(if (!is.null(table$joint)) c(joint = "black"), stats::setNames(c(draw_blue, "#d9730d", "#2a8c6a")[seq_along(named)], named))
  # the ends of the band are far wider than the lines
  view <- 1.1 * max(abs(lines$residual), abs(band$lower[ceiling(length(at) / 2)]))
  if (!difference) {
    lines$residual <- lines$residual + lines$expected
    band[c("lower", "upper")] <- band[c("lower", "upper")] + band$expected
  }
  grey <- lines[!lines$line %in% names(colours), ]
  ggplot2::ggplot(lines, ggplot2::aes(x = .data$expected, y = .data$residual)) +
    ggplot2::geom_ribbon(
      ggplot2::aes(x = .data$expected, ymin = .data$lower, ymax = .data$upper), data = band, fill = "grey50", alpha = 0.2, inherit.aes = FALSE
    ) +
    ggplot2::geom_abline(slope = if (difference) 0 else 1, intercept = 0, linetype = "dotted") +
    (if (nrow(grey) > 0L) ggplot2::geom_line(ggplot2::aes(group = .data$line), data = grey, colour = "grey55", linewidth = 0.4)) +
    ggplot2::geom_line(ggplot2::aes(colour = .data$line), data = lines[lines$line %in% names(colours), ], linewidth = 0.9) +
    (if (length(colours) > 0L) ggplot2::scale_colour_manual(values = colours, breaks = names(colours), name = NULL)) +
    (if (difference) ggplot2::coord_cartesian(ylim = c(-view, view))) +
    ggplot2::labs(
      x = "Gaussian quantile", y = if (difference) "deviation" else "quantile residual",
      caption = if (length(out) > 3L) paste("also outside the band:", paste(out[-(1:3)], collapse = ", "))
    ) + draw_theme()
}

# The ranks at which a line of `n` sorted residuals is drawn: all of them up to 150, then denser near the ends.
ranks_of <- function(n) {
  if (n <= 150L) return(seq_len(n))
  low <- round(exp(seq(0, log((n + 1) / 2), length.out = 75L)))
  sort(unique(c(low, n + 1 - low)))
}

# The probability to leave out on each side at each rank `at`, so that `n` sorted residuals are inside the band at all of these ranks
# with probability `level`: a quantile over 10000 samples, whose uniform order statistics are sums of exponentials.
tail_of_band <- function(at, n, level) {
  before <- get0(".Random.seed", envir = globalenv(), inherits = FALSE)
  on.exit(if (is.null(before)) rm(".Random.seed", envir = globalenv()) else assign(".Random.seed", before, envir = globalenv()))
  set.seed(1)
  gaps <- diff(c(0, at, n + 1))
  sums <- matrix(stats::rgamma(10000 * length(gaps), rep(gaps, each = 10000)), 10000)
  for (k in seq_along(gaps)[-1L]) sums[, k] <- sums[, k - 1L] + sums[, k]
  smallest <- rep(1, 10000)
  for (k in seq_along(at)) {
    p <- stats::pbeta(sums[, k] / sums[, length(gaps)], at[k], n + 1 - at[k])
    smallest <- pmin(smallest, p, 1 - p)
  }
  stats::quantile(smallest, 1 - level, names = FALSE)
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

# A variable of the model as it was given, or a column of the table by its name; TRUE and FALSE become the levels of a factor.
variable_of_rows <- function(f, name) {
  x <- columns_of_rows(f)[[name]]
  x <- f@data$variables[[name]] %||% x
  if (is.logical(x)) factor(x, levels = c(FALSE, TRUE)) else x
}

draw_autocorrelation <- function(f, partial, squared, level, r = residuals(f)$residual) {
  one_response_only(f, "autocorrelation_plot()")
  if (squared) r <- r^2
  at <- series_of_rows(f)
  values <- lapply(split(seq_along(r), at$series), function(i) (r - mean(r))[i[order(at$time[i])]])
  n <- length(r)
  lags <- seq_len(min(floor(10 * log10(n)), max(lengths(values)) - 1L))
  rho <- vapply(lags, function(h) {
    sum(vapply(values, function(v) if (length(v) > h) sum(v[seq_len(length(v) - h)] * v[-seq_len(h)]) else 0, 1))
  }, 1) / sum(unlist(values)^2)
  if (partial) rho <- partial_of(rho)
  # one band for all the lags together
  end <- stats::qnorm((1 + level^(1 / length(lags))) / 2) / sqrt(n)
  ggplot2::ggplot(data.frame(lag = lags, autocorrelation = rho), ggplot2::aes(x = .data$lag, y = .data$autocorrelation)) +
    ggplot2::annotate("rect", xmin = -Inf, xmax = Inf, ymin = -end, ymax = end, fill = "grey50", alpha = 0.2) + ggplot2::geom_hline(yintercept = 0) +
    ggplot2::geom_segment(ggplot2::aes(xend = .data$lag, yend = 0), colour = draw_blue, linewidth = 0.9) +
    ggplot2::labs(x = "lag", y = paste0(if (partial) "partial ", "autocorrelation", if (squared) " of squares")) + draw_theme()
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
  roles <- response_roles(f@data$model@response)
  if (has_several_responses(f@data$model@distrib)) return(draw_simulated_columns(f, roles, nsim, difference))
  if (is.null(roles$y)) return(draw_censored(f, roles, nsim %||% 20, difference))
  y <- roles$y
  observed <- as.numeric(columns_of_rows(f)[[y]])
  law <- base_law(f@data$model@distrib)@name
  if (law == "bernoulli") return(draw_simulated_shares(f, nsim, difference, observed, y))
  if (law == "ordinal" || univariate_laws[[law]]$discrete) return(draw_simulated_counts(f, nsim, difference, observed, y))
  if (f@data$model@response@name %in% transformed_responses) {
    drawn <- draws_of(f)(nsim %||% 20)
    # a draw at an end of the response can be infinite
    drawn[!is.finite(drawn)] <- NA
    lower <- if (f@data$model@response@name == "box_cox_response") 0 else -Inf
    return(draw_densities(observed, drawn, c(lower, Inf), FALSE, difference, y))
  }
  possible <- possible_values(f@data$model@distrib)
  circular <- f@data$model@distrib@name == "vonmises"
  points <- points_of_mass(f@data$model@distrib)
  if (length(points) == 0L) return(draw_densities(observed, draws_of(f)(nsim %||% 20), possible, circular, difference, y))
  # a density cannot show values that occur many times: their proportions are in a panel of their own
  drawn <- draws_of(f)(nsim %||% 100)
  at <- seq_along(points)
  counted <- function(v) tabulate(match(v, points), length(points))
  counts <- matrix(apply(drawn, 2L, counted), nrow = length(points))
  known <- sum(!is.na(observed))
  shares <- draw_shades(
    data.frame(x = at, observed = counted(observed) / known), shades_of(counts, at - 0.4, at + 0.4, rep(known, length(points))),
    if (difference) rowMeans(counts) / known
  ) + ggplot2::scale_x_continuous(breaks = at, labels = format(points, trim = TRUE), limits = c(0.5, length(points) + 0.5), minor_breaks = NULL) +
    ggplot2::labs(x = y, y = simulated_label("proportion", difference)) + ggplot2::theme(legend.position = "none")
  others <- function(v) replace(v, v %in% points, NA)
  curves <- draw_densities(
    others(observed), apply(drawn[, seq_len(min(ncol(drawn), nsim %||% 20)), drop = FALSE], 2L, others), possible, circular, difference,
    paste0(y, ", without ", paste(format(points, trim = TRUE), collapse = " and "))
  )
  patchwork::wrap_plots(shares, curves, widths = c(length(points), 5))
}

# The values to which adjusted_distrib() gives a probability of their own.
points_of_mass <- function(d) {
  points <- NULL
  while (!is.null(d@values$distrib)) {
    if (d@name == "adjusted") points <- c(points, d@values$at)
    d <- d@values$distrib
  }
  sort(unname(points))
}

# Several continuous responses: the densities of each, side by side.
draw_simulated_columns <- function(f, roles, nsim, difference) {
  distrib <- f@data$model@distrib
  # each response of a copula has a distrib of its own, and a count is drawn as one
  margins <- if (S7::S7_inherits(distrib, copula_class)) distrib@values$margins
  if ((is.null(margins) && !is_vector_distrib(distrib)) || !all(names(roles) == "y")) {
    stop_laplace(
      "not_available", paste0("`simulation_plot()` does not draw several responses ", if (is.null(margins)) "with this distrib." else "when one is censored."),
      where = "`plot()`"
    )
  }
  names <- unlist(roles[names(roles) == "y"], use.names = FALSE)
  counts <- vapply(margins %||% list(), any_discrete, TRUE)
  nsim <- nsim %||% if (any(counts)) 100 else 20
  drawn <- as.matrix(simulate(f, nsim = nsim))
  join_plots(lapply(seq_along(names), function(j) {
    own <- drawn[, seq(j, ncol(drawn), by = length(names)), drop = FALSE]
    own_distrib <- margins[[j]] %||% distrib
    observed <- as.numeric(columns_of_rows(f)[[names[j]]])
    if (any(counts) && counts[j]) {
      return(draw_simulated_counts(f, nsim, difference, observed, names[j], function(k) own[, seq_len(k), drop = FALSE]))
    }
    possible <- if (is.null(margins)) c(-Inf, Inf) else possible_values(own_distrib)
    # 20 lines are enough beside the shades of a count
    if (any(counts)) own <- own[, seq_len(min(nsim, 20)), drop = FALSE]
    draw_densities(observed, own, possible, own_distrib@name == "vonmises", difference, names[j])
  })) + patchwork::plot_layout(guides = "collect") & ggplot2::theme(legend.position = "bottom")
}

# The density of `observed` over those of the columns of `drawn`.
draw_densities <- function(observed, drawn, possible, circular, difference, label) {
  ends <- range(observed, drawn, na.rm = TRUE)
  curve <- function(v) density_between(v[!is.na(v)], possible, circular, ends)
  heights <- apply(drawn, 2L, curve)
  middle <- if (difference) rowMeans(heights) else 0
  x <- seq(ends[1L], ends[2L], length.out = 512L)
  long <- data.frame(x = x, density = as.vector(heights - middle), draw = rep(seq_len(ncol(drawn)), each = 512L))
  ggplot2::ggplot(long, ggplot2::aes(x = .data$x, y = .data$density)) +
    ggplot2::geom_line(ggplot2::aes(group = .data$draw, colour = "simulated"), linewidth = 0.3) +
    ggplot2::geom_line(ggplot2::aes(colour = "observed"), data = data.frame(x = x, density = curve(observed) - middle), linewidth = 0.9) +
    ggplot2::scale_colour_manual(values = c(observed = draw_blue, simulated = "grey60"), name = NULL) +
    ggplot2::labs(x = label, y = simulated_label("density", difference)) + draw_theme()
}

# The density at 512 points between `ends`. A response with a smallest or a largest value `possible` loses there what the kernel puts
# beyond it: the mirror images of the values give it back, or those one turn away for an angle.
density_between <- function(v, possible, circular, ends) {
  bandwidth <- stats::bw.nrd0(v)
  limits <- possible[is.finite(possible)]
  images <- if (circular) c(v - 2 * pi, v + 2 * pi) else as.vector(outer(-v, 2 * limits, `+`))
  # an image that is far from the plot has no part in it
  images <- images[images > ends[1L] - 4 * bandwidth & images < ends[2L] + 4 * bandwidth]
  all <- c(v, images)
  stats::density(all, bw = bandwidth, from = ends[1L], to = ends[2L], n = 512L)$y * length(all) / length(v)
}

# A censored response: the probability that the response before censoring is larger than t, estimated from what is known of each
# row, over the same proportion in the simulated responses, which have no censoring.
draw_censored <- function(f, roles, nsim, difference) {
  law <- base_law(f@data$model@distrib)@name
  discrete <- law == "ordinal" || univariate_laws[[law]]$discrete
  # each response is known to be in (from, to], or is `from` when they are equal
  known <- known_values(f, roles)
  from <- known$lower
  to <- known$upper
  if (discrete && is.null(roles$time)) from <- from - (from < to)
  if (discrete && f@data$model@response@name == "left_censored_response") to <- to - (from < to)
  known <- distribution_of_intervals(from, to, discrete)
  drawn <- draws_of(f)(nsim)
  finite <- c(known$lower, known$upper)
  finite <- finite[is.finite(finite)]
  ends <- c(min(finite, stats::quantile(drawn, 0.005, na.rm = TRUE)), max(finite))
  t <- if (discrete && diff(ends) < 1000) seq(floor(ends[1L]), ends[2L]) else seq(ends[1L], ends[2L], length.out = 512L)
  above <- function(v) 1 - findInterval(t, sort(v)) / sum(!is.na(v))
  heights <- apply(drawn, 2L, above)
  middle <- if (difference) rowMeans(heights) else 0
  long <- data.frame(t = t, probability = as.vector(heights - middle), draw = rep(seq_len(nsim), each = length(t)))
  own <- data.frame(t = t, probability = probability_above(known, t, discrete) - middle)
  line <- if (discrete) ggplot2::geom_step else ggplot2::geom_line
  ggplot2::ggplot(long, ggplot2::aes(x = .data$t, y = .data$probability)) +
    line(ggplot2::aes(group = .data$draw, colour = "simulated"), linewidth = 0.3) +
    line(ggplot2::aes(colour = "observed"), data = own[!is.na(own$probability), ], linewidth = 0.9) +
    ggplot2::scale_colour_manual(values = c(observed = draw_blue, simulated = "grey60"), name = NULL) +
    ggplot2::labs(x = "t", y = simulated_label("P(Y > t)", difference)) + draw_theme()
}

# Turnbull's estimate of a distribution from intervals (from, to], where equal ends are an exact value: the probability `p` of
# each innermost interval (lower, upper]. With right censoring only it is the Kaplan-Meier estimate.
distribution_of_intervals <- function(from, to, discrete) {
  # The steps below are slow with many intervals: more than 1000 ends are moved to the nearest of 500 quantiles of them.
  between <- from < to & is.finite(to)
  if (any(between) && length(unique(c(from, to))) > 1000L) {
    ends <- c(from, to)
    grid <- unique(stats::quantile(ends[is.finite(ends)], seq(0, 1, length.out = 500L), type = 1L, names = FALSE))
    nearest <- function(v) ifelse(is.finite(v), grid[findInterval(v, (grid[-1L] + grid[-length(grid)]) / 2) + 1L], v)
    from <- nearest(from)
    to <- nearest(to)
  }
  # places on the line: 2k - 1 is the k-th end, 2k the gap after it; whole numbers have no gaps
  ends <- sort(unique(c(from, to)))
  start <- 2 * match(from, ends) - ifelse(from == to, 1, 0)
  end <- 2 * match(to, ends) - 1
  # an interval is innermost when an end follows its start before another start does
  starts <- sort(unique(start))
  stops <- sort(unique(end))
  stop_after <- stops[findInterval(starts, stops, left.open = TRUE) + 1L]
  inner <- stop_after < c(starts[-1L], Inf)
  starts <- starts[inner]
  stops <- stop_after[inner]
  # the innermost intervals that each row contains, equal rows once
  first <- findInterval(start, starts, left.open = TRUE) + 1L
  last <- findInterval(end, stops)
  m <- length(starts)
  pair <- first + (last - 1) * (m + 1)
  rows <- !duplicated(pair)
  times <- tabulate(match(pair, pair[rows]))
  first <- first[rows]
  last <- last[rows]
  sums <- function(at) {
    order <- order(at)
    upto <- findInterval(seq_len(m + 1L), at[order])
    function(w) diff(c(0, c(0, cumsum(w[order]))[upto + 1L]))
  }
  opened <- sums(first)
  closed <- sums(last + 1L)
  p <- rep(1 / m, m)
  for (step in seq_len(5000L)) {
    below <- c(0, cumsum(p))
    w <- times / (below[last + 1L] - below[first])
    new <- p * cumsum(opened(w) - closed(w))[seq_len(m)] / length(from)
    change <- max(abs(cumsum(new - p)))
    p <- new
    if (change < 1e-6) break
  }
  lower <- ends[ceiling(starts / 2)]
  upper <- ends[(stops + 1) / 2]
  # a whole number above `lower` and up to `upper`
  if (discrete) lower <- ifelse(lower < upper & is.finite(lower), lower + 1, lower)
  list(p = p / sum(p), lower = lower, upper = upper)
}

# P(Y > t), with the probability of an interval spread evenly inside it, and `NA` where the data say nothing: in an interval without
# an end.
probability_above <- function(known, t, discrete) {
  p <- known$p
  at <- findInterval(t, known$lower)
  inside <- pmax(at, 1L)
  lower <- known$lower[inside]
  upper <- known$upper[inside]
  part <- ifelse(at == 0L, 0, ifelse(t >= upper, 1, (t - lower + discrete) / (upper - lower + discrete)))
  part[at > 0L & t > lower - discrete & t < upper & (is.infinite(lower) | is.infinite(upper))] <- NA
  above <- 1 - c(0, cumsum(p))[inside] - p[inside] * part
  # an open interval with no probability leaves the curve as it is
  open <- is.na(above) & p[inside] < 1e-6
  above[open] <- 1 - c(0, cumsum(p))[inside][open]
  pmin(pmax(above, 0), 1)
}

# `short` is the name in the difference from the mean of the simulated responses.
simulated_label <- function(name, difference, short = name) if (difference) paste(short, "- simulated mean") else name

# Fewer draws for many rows, where each draw takes longer.
number_of_draws <- function(nsim, rows) nsim %||% min(1000, max(20, floor(2e6 / rows)))

# How many observations have each value of the response, in the data and in the simulated responses.
draw_simulated_counts <- function(f, nsim, difference, observed, y, drawn = draws_of(f)) {
  nsim <- number_of_draws(nsim, length(observed))
  part <- drawn(min(nsim, 100))
  ends <- range(observed, stats::quantile(part, c(0.005, 0.995), na.rm = TRUE, type = 1L))
  # more than 30 values are joined in groups of equal width on the scale sqrt(y + 1/2), which are narrow where the values are small
  joined <- diff(ends) >= 30
  starts <- if (joined) widening_groups(ends) else ends[1L]:(ends[2L] + 1)
  bars <- length(starts) - 1L
  counted <- function(v) tabulate(findInterval(v, starts), bars + 1L)[seq_len(bars)]
  counts <- count_draws(drawn, nsim, counted, bars, part)
  # the edges of value k are k - 1/2 and k + 1/2
  edges <- if (joined) sqrt(starts) else starts - 0.5
  middle <- (edges[-1L] + edges[-length(edges)]) / 2
  half <- 0.4 * diff(edges)
  points <- data.frame(x = middle, observed = counted(observed))
  labels <- response_labels(f@data)
  ticks <- if (joined) square_root_breaks(ends)
  draw_shades(points, shades_of(counts, middle - half, middle + half), if (difference) rowMeans(counts)) +
    (if (!is.null(labels)) ggplot2::scale_x_continuous(breaks = seq_along(labels), labels = labels, minor_breaks = NULL)) +
    (if (joined) ggplot2::scale_x_continuous(breaks = (sqrt(ticks) + sqrt(ticks + 1)) / 2, labels = ticks, minor_breaks = NULL)) +
    ggplot2::scale_y_continuous(breaks = function(range) unique(floor(pretty(range)))) +
    ggplot2::labs(x = y, y = simulated_label("number of observations", difference, "number"))
}

# The first value of each group from `ends[1]` to `ends[2]`, and the one after the last group. No group is narrower than the one before.
widening_groups <- function(ends) {
  after <- ends[2L] + 1
  starts <- unique(round(seq(sqrt(ends[1L]), sqrt(after), length.out = 31L)^2))
  starts <- ends[1L] + c(0, cumsum(cummax(diff(starts))))
  starts <- starts[starts < after]
  # a last group that is too short becomes a part of the one before it
  width <- diff(starts)
  if (length(width) > 0L && after - starts[length(starts)] < width[length(width)]) starts <- starts[-length(starts)]
  c(starts, after)
}

# A function that draws responses as a matrix with one column for each. A row with `entry` or `exit` is in the data only because its
# response is between them, so its draws are too: `simulate()` draws again until each row has `k` of them, at most 20 times, and what
# is still missing is `NA`.
draws_of <- function(f) {
  drawn <- function(k) matrix(unlist(lapply(simulate(f, nsim = k), as.numeric), use.names = FALSE), ncol = k)
  window <- response_roles(f@data$model@response)[c("entry", "exit")]
  window <- lapply(Filter(Negate(is.null), window), function(name) as.numeric(columns_of_rows(f)[[name]]))
  if (length(window) == 0L) return(drawn)
  if (length(f@names$effects) > 0L) {
    stop_laplace(
      "not_available", "a response with `entry` or `exit` cannot be simulated with random effects in this version.", where = "`plot()`"
    )
  }
  function(k) {
    out <- matrix(NA_real_, f@data$rows, k)
    found <- integer(f@data$rows)
    for (again in seq_len(20L)) {
      y <- drawn(k)
      inside <- y > (window$entry %||% -Inf) & y <= (window$exit %||% Inf)
      for (j in seq_len(k)) {
        rows <- which(inside[, j] & found < k)
        found[rows] <- found[rows] + 1L
        out[cbind(rows, found[rows])] <- y[rows, j]
      }
      if (all(found == k)) break
    }
    out
  }
}

# `counted()` of each of `nsim` draws, 100 at a time, so that never all of them are in memory; `part`, the first ones.
count_draws <- function(drawn, nsim, counted, rows, part = drawn(min(nsim, 100))) {
  counts <- matrix(apply(part, 2L, counted), nrow = rows)
  while (ncol(counts) < nsim) counts <- cbind(counts, matrix(apply(drawn(min(nsim - ncol(counts), 100)), 2L, counted), nrow = rows))
  counts
}

# The probabilities of a response of 0 and 1, the responses, and a function that draws `k` of them, for the rows that have both. With
# random effects the probabilities are at effects 0 and the draws have new effects: groups made with the estimated effects, which
# come from the same responses, put a quarter of the points outside the simulated ones when the model is right.
probabilities_of <- function(f, observed) {
  effects <- length(f@names$effects) > 0L && is.null(own_series(f))
  p <- if (effects) predict(f, what = moment_values(), effects = zero_effects())$mean else fitted(f, what = moment_values())$mean
  known <- !is.na(p) & !is.na(observed)
  p <- p[known]
  list(p = p, observed = observed[known], effects = effects, draw = if (effects) {
    function(k) draws_of(f)(k)[known, , drop = FALSE]
  } else {
    function(k) matrix(as.integer(stats::runif(length(p) * k) < p), ncol = k)
  })
}

# A response of 0 and 1: the proportion of 1 in groups of observations with similar fitted probabilities.
draw_simulated_shares <- function(f, nsim, difference, observed, y) {
  shares <- shares_in_groups(probabilities_of(f, observed), number_of_draws(nsim, length(observed)))
  draw_shades(shares$points, shares$shades, if (difference) shares$middle) + share_scale("x") + (if (!difference) share_scale("y")) +
    ggplot2::labs(x = "fitted probability", y = simulated_label(paste("proportion of", y, "= 1"), difference, "proportion"))
}

# Ordered categories: the same for each question "is the response above this category?", in a panel for each.
draw_category_shares <- function(f, observed, y) {
  labels <- response_labels(f@data)
  effects <- length(f@names$effects) > 0L
  p <- as.matrix(if (effects) predict(f, what = category_values(), effects = zero_effects()) else fitted(f, what = category_values()))
  known <- !is.na(observed) & !is.na(rowSums(p))
  nsim <- number_of_draws(NULL, length(observed))
  drawn <- draws_of(f)(nsim)[known, , drop = FALSE]
  names <- paste(y, ">", labels[-length(labels)])
  panels <- lapply(seq_along(names), function(k) {
    above <- rowSums(p[known, -seq_len(k), drop = FALSE])
    shares <- shares_in_groups(list(p = above, observed = observed[known] > k, effects = effects, drawn = drawn > k), nsim)
    lapply(shares[c("points", "shades")], function(d) cbind(d, panel = factor(rep(names[k], nrow(d)), levels = names)))
  })
  joined <- function(part) do.call(rbind, lapply(panels, `[[`, part))
  ticks <- if (length(names) > 1L) c(0, 0.1, 0.5, 0.9, 1)
  draw_shades(joined("points"), joined("shades")) + ggplot2::facet_wrap(ggplot2::vars(.data$panel)) + share_scale("x", ticks) +
    share_scale("y", ticks) + ggplot2::geom_abline(linetype = "dotted") + ggplot2::labs(x = "fitted probability", y = "proportion")
}

# An axis of probabilities that spreads out those near 0 and 1.
share_scale <- function(axis, ticks = NULL) {
  ticks <- ticks %||% c(0, 0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98, 1)
  scale <- if (axis == "x") ggplot2::scale_x_continuous else ggplot2::scale_y_continuous
  scale(limits = c(0, 1), breaks = ticks, labels = ticks, minor_breaks = NULL, transform = "asn")
}

# At most ten groups of rows with similar probabilities `made$p`: the proportion of 1 in each and its distribution in `nsim` simulated
# responses, which are the columns of `made$drawn` or come from the function `made$draw`.
shares_in_groups <- function(made, nsim) {
  p <- made$p
  observed <- made$observed
  distinct <- signif(p, 10L)
  group <- if (length(unique(distinct)) <= 10L) {
    match(distinct, sort(unique(distinct)))
  } else {
    k <- min(10L, max(2L, length(p) %/% 10L))
    as.integer(factor(findInterval(p, stats::quantile(p, seq_len(k - 1L) / k), left.open = TRUE)))
  }
  size <- tabulate(group)
  ones <- function(v) tabulate(group[v == 1], length(size))
  counts <- count_draws(made$draw, nsim, ones, length(size), made$drawn %||% made$draw(min(nsim, 100)))
  points <- data.frame(x = if (made$effects) rowMeans(counts) / size else as.vector(tapply(p, group, mean)), observed = as.vector(tapply(observed, group, mean)))
  # columns of one width on the scale of the axis
  at <- asin(sqrt(points$x))
  half <- 0.45 * min(0.04, max(0.01, min(diff(sort(at)), 0.04)))
  edge <- function(a) sin(pmin(pmax(a, 0), pi / 2))^2
  list(points = points, shades = shades_of(counts, edge(at - half), edge(at + half), size), middle = rowMeans(counts) / size)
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
