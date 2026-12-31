#' Curves of a model fit
#'
#' Evaluates each \code{\link{s}}, \code{\link{te}}, \code{\link{seg}}, \code{\link{jump}}, or \code{\link{jseg}} term on
#' the equation scale (before applying the inverse of the link) on a grid or at rows of `newdata`, with pointwise
#' confidence intervals.
#'
#' Let \eqn{b} be the row of basis functions at a grid point, \eqn{m} the mean of those rows over the fit data, and
#' \eqn{\hat{\beta}} the term's coefficients.
#' For a smooth without `by` in an equation whose intercept is estimated (not held), the curve value is
#' \eqn{(b - m)^\top \hat{\beta}}, so the curve has mean `0` over the fit rows and adds up with the displayed intercept.
#' For one curve read at two variables (`shared` of \code{\link{laplace_model}}), \eqn{m} is the mean over the rows of both
#' variables together, so the curve is the same function in both places.
#' For every other term, including curves with `by` and equations with a held intercept, the value is
#' \eqn{b^\top \hat{\beta}}.
#' The variable of a smooth of another parameter, such as `s(predictor_of(mu))`, is not a column of the data: the grid goes
#' from the smallest to the largest value that it has in the rows of the fit, and `newdata` gives it in a column with the
#' name `predictor_of(mu)`. The mean \eqn{m} is taken at the estimated values, which count as known in the interval.
#' For a curve multiplied by a numeric variable, such as `s(x, by = z)`, `z` is set to `1` when `newdata` is `NULL`;
#' when `newdata` is supplied, the curve is multiplied by the values of `z` in `newdata`.
#'
#' Each pointwise interval is \eqn{\hat{f} \pm z_{(1 + \mathrm{level})/2}\,\mathrm{se}(\hat{f})}, where \eqn{\hat{f}}
#' is the curve value and \eqn{z_q = \Phi^{-1}(q)} is the \eqn{q}-quantile of the standard normal distribution.
#' For a smooth term, these Bayesian pointwise intervals use the posterior covariance of the coefficients (Nychka, 1988;
#' Marra and Wood, 2012): with row \eqn{w} (equal to \eqn{b - m} when centered and \eqn{b} otherwise),
#' \eqn{\mathrm{se}(\hat{f}) = \bigl(w^\top P w + s^\top W s\bigr)^{1/2}}, where \eqn{P = (\mathcal{I} + H_S)^{-1}} is
#' the conditional covariance of the coefficients estimated inside the Laplace approximation, \eqn{W} is the covariance of
#' the hyperparameters and any unpenalized coefficients estimated together with them, and \eqn{s} is the derivative of
#' \eqn{w^\top \hat{x}} with respect to them (the term \eqn{s^\top W s} is added when a coefficient in the row is
#' estimated together with the hyperparameters; intercept uncertainty is excluded).
#' For a break-point curve (Muggeo, 2003) of the average subject,
#' \eqn{\mathrm{se}(\hat{f}) = \bigl(s^\top V s\bigr)^{1/2}}, where \eqn{V} is the covariance of the shared coefficients
#' and \eqn{s} is the curve's derivative with respect to them; jump positions are treated as known.
#' For break-points that vary across groups, omitting the grouping column from `newdata` evaluates the curve at zero
#' group effects (the average subject), which differs from the average of the group curves because break-points enter
#' nonlinearly.
#' Including the grouping column evaluates each group's curve without a standard error.
#'
#' When the standard error of a curve cannot be computed, `se`, `lower`, and `upper` are `NA`, and the warning
#' `laplace_warning_no_interval` gives the reason.
#'
#' @param object A model fitted by \code{\link{laplace}}. Models without an `s()`, `te()`, `seg()`, `jump()`, or
#'   `jseg()` term are refused.
#' @param term Character vector naming the curve terms to evaluate, such as `"mu:s(age)"`, or `NULL`, which selects all
#'   curves whose break-point equations do not depend on additional explanatory variables (or the first curve if all do).
#'   Unknown names are refused.
#' @param newdata Data frame or named list of columns with the same number of rows that contains points for the curve
#'   variables, or `NULL`, which builds an evenly spaced grid from minimum to maximum for numeric variables and uses all
#'   levels for factors. Missing values are refused, and `NULL` is refused when break-point positions depend on additional
#'   explanatory variables.
#' @param n Number of grid points (at least `2`) for a one-variable curve when `newdata` is `NULL`. For surfaces of two
#'   or more variables, `n` is ignored and `40` grid points are used per variable.
#' @param level Probability level of the pointwise confidence intervals, strictly between `0` and `1`.
#'
#' @return A data frame with column `term`, one column for each variable that the selected curves read (`NA` where a curve
#'   does not read that variable), and columns `estimate`, `se`, `lower`, and `upper`.
#' @references
#' Nychka, D. (1988). Bayesian confidence intervals for smoothing splines. *Journal of the American Statistical
#' Association*, 83(404), 1134--1143. \doi{10.1080/01621459.1988.10478711}
#'
#' Marra, G. and Wood, S. N. (2012). Coverage properties of confidence intervals for generalized additive model components.
#' *Scandinavian Journal of Statistics*, 39(1), 53--74. \doi{10.1111/j.1467-9469.2011.00760.x}
#'
#' Muggeo, V. M. R. (2003). Estimating regression models with unknown break-points. *Statistics in Medicine*, 22(19),
#' 3055--3071. \doi{10.1002/sim.1545}
#' @seealso \code{\link{curve_plot}}, \code{\link{plot.laplace_fit}}, \code{\link{s}}, \code{\link{te}},
#'   \code{\link{seg}}
#' @examples
#' \dontrun{
#' m <- laplace_model(
#'   response = dist,
#'   distrib = gamma1_distrib(),
#'   formula = list(mu ~ 1 + s(speed))
#' )
#' f <- laplace(model = m, data = cars)
#' curves <- term_curve(object = f, term = "mu:s(speed)")
#' plot(estimate ~ speed, data = curves, type = "l")
#' }
#' @export
term_curve <- function(object, term = NULL, newdata = NULL, n = 100, level = 0.95) {
  exact_arguments("term_curve")
  where <- "`term_curve()`"
  check_object(object, fit_class, "object", where, "laplace()")
  check_number(n, "n", where, lower = 2, whole = TRUE)
  check_number(level, "level", where, lower = 0, upper = 1, closed = FALSE)
  curves <- c(object@names$smooths, object@names$bends)
  if (length(curves) == 0L) {
    stop_laplace(
      "not_applicable", "the model has no curve: no term is a `s()`, `te()`, `seg()`, `jump()` or `jseg()`.", where = where
    )
  }
  if (is.null(term)) {
    term <- names(curves)
    if (is.null(newdata)) term <- term[vapply(curves, function(curve) length(curve$others) == 0L, TRUE)]
    if (length(term) == 0L) term <- names(curves)[1L]
  } else if (!is.character(term) || !all(term %in% names(curves))) {
    stop_laplace(
      "unknown_name", paste0("`term` must be the name of a curve: ", quoted(names(curves)), "."), where = where, argument = "term"
    )
  }
  tables <- lapply(term, function(name) one_term_curve(object, name, curves[[name]], newdata, n, where))
  variables <- unique(unlist(lapply(tables, function(t) setdiff(names(t), c("estimate", "se", "why")))))
  filled <- lapply(tables, function(t) {
    t[setdiff(variables, names(t))] <- NA
    t[c(variables, "estimate", "se", "why")]
  })
  out <- do.call(rbind, filled)
  out$why <- NULL
  for (i in which(vapply(tables, function(t) any(nzchar(t$why)), TRUE))) {
    warning(warningCondition(
      paste0(where, ": no interval for `", term[i], "`: ", plain_words(tables[[i]]$why[nzchar(tables[[i]]$why)][1L]), "."),
      class = c("laplace_warning_no_interval", "laplace_warning"), call = NULL
    ))
  }
  half <- stats::qnorm((1 + level) / 2) * out$se
  out$lower <- out$estimate - half
  out$upper <- out$estimate + half
  rownames(out) <- NULL
  out
}

one_term_curve <- function(f, name, curve, newdata, n, where) {
  columns <- c(curve$variables, curve$by)
  if (is.null(newdata) && length(curve$others) > 0L) {
    stop_laplace(
      "missing_argument", paste0("the break-points of `", name, "` depend on ", quoted(curve$others), ", and no value is given."),
      "Give `newdata`, with a column for each of them.", where, "newdata"
    )
  }
  if (!is.null(newdata)) {
    read <- function(column) c(f@data$learned$recipes[[column]]$variables, column)
    columns <- c(columns, curve$others, Filter(function(g) any(read(g) %in% names(newdata)), curve$groupings))
  }
  # the value of another parameter is no column of the data
  argument <- if (!is.null(curve$parameter)) curve$variables
  columns <- setdiff(columns, argument)
  if (is.null(newdata)) {
    each <- if (length(curve$variables) == 1L) n else 40L
    seen <- c(if (!is.null(argument)) stats::setNames(list(argument_values(f, curve)), argument), f@data$columns[columns])
    grid <- lapply(seen, function(x) {
      if (is.factor(x)) factor(levels(x), levels = levels(x)) else seq(min(x), max(x), length.out = each)
    })
    if (!is.null(curve$by) && !is.factor(grid[[curve$by]])) grid[[curve$by]] <- 1
    grid <- expand.grid(grid, KEEP.OUT.ATTRS = FALSE)
    made <- list(columns = as.list(grid), matrices = list(), rows = nrow(grid))
  } else {
    learned <- f@data$learned
    learned$left_out <- NULL  # columns of the equation, which the curve does not read
    made <- new_rows(learned, newdata, where, columns)
    if (!is.null(argument)) {
      x <- newdata[[argument]]
      if (!is.numeric(x) || !all(is.finite(x))) {
        stop_laplace(
          "missing_argument", paste0("`newdata` must have a column `", argument, "` of finite numbers."),
          paste0("Write `newdata = list(\"", argument, "\" = c(0, 1))`, with your values."), where, "newdata"
        )
      }
      made$columns[[argument]] <- as.double(x)
    }
    grid <- as.data.frame(made$columns[c(argument, columns)], optional = TRUE)
  }
  if (!is.null(argument)) names(made$columns)[names(made$columns) == argument] <- "argument"
  key <- strsplit(names(f@names$terms)[match(name, f@names$terms)], "\r", fixed = TRUE)[[1L]]
  # the library has the slope before the break-points as a term of its own
  slope <- if (!is.null(curve$slope)) {
    # that term has the other columns of the equation too: at zero they add nothing to the curve
    one <- new_rows(f@data$learned, one_row(f@data$learned$variables), where)$columns
    for (column in setdiff(names(Filter(function(x) !is.factor(x), one)), names(made$columns))) {
      x <- one[[column]]
      made$columns[[column]] <- if (length(dim(x)) == 2L) matrix(0, made$rows, ncol(x)) else double(made$rows)
    }
    rows <- coefficient_rows(f)
    rows$term[match(curve$slope, rows$name)]
  }
  t <- ask_fit(f, "term_curve", equation = key[1L], terms = as.list(c(slope, key[2L])), data = made, where = where)$term_curve
  data.frame(
    term = name, grid, estimate = t$estimate, se = t$standard_error, why = t$no_error_because, check.names = FALSE
  )
}

# The values that the variable of a smooth of another parameter has in the rows of the fit; the ends of its basis when the
# fit has no rows.
argument_values <- function(f, curve) {
  if (isTRUE(f@data$without_rows)) return(curve$range)
  fitted(f, what = parameter_values(names = curve$parameter, link_scale = startsWith(curve$references, "predictor_of(")))[[1L]]
}
