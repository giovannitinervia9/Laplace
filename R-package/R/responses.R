#' Exact response with an observation window
#'
#' Builds a response object for a response column that is observed exactly, optionally restricted to an observation
#' window.
#' It is passed to the `response` argument of \code{\link{laplace_model}}.
#'
#' A response that is observed exactly without an observation window can be written directly as the unquoted column name
#' in \code{\link{laplace_model}}, contributing \eqn{\ell_i(\theta) = \log f(y_i; \theta)}, where \eqn{f} is the density
#' or probability mass function of `distrib`. When `entry` (\eqn{e_i}) or `exit` (\eqn{u_i}) is given, row \eqn{i} is
#' observed only if \eqn{e_i < Y_i \le u_i} (with \eqn{e_i = -\infty} if `entry` is `NULL`, \eqn{u_i = \infty} if `exit`
#' is `NULL`, and \eqn{e_i < u_i} required), and contributes
#' \deqn{\ell_i(\theta) = \log f(y_i; \theta) - \log P(e_i < Y_i \le u_i; \theta).}
#' Because \eqn{P(e_i < Y_i \le u_i; \theta)} is evaluated at each row's own parameters, random effects and mixture
#' weights describe the recorded units rather than the population before selection.
#' Multiple exact responses without windows are written with `c(y1, y2)` in \code{\link{laplace_model}}.
#'
#' @param y Unquoted name of the response column in the data. It has no default.
#' @param entry Unquoted name of a column for the excluded lower bound of the observation window \eqn{(\text{entry},
#'   \text{exit}]}, or `NULL` (the default, no lower bound).
#' @param exit Unquoted name of a column for the included upper bound of the observation window \eqn{(\text{entry},
#'   \text{exit}]}, or `NULL` (the default, no upper bound).
#'
#' @return A `laplace_response` response.
#' @seealso \code{\link{right_censored_response}}, \code{\link{left_censored_response}},
#'   \code{\link{interval_censored_response}}, \code{\link{box_cox_response}},
#'   \code{\link{yeo_johnson_response}}, \code{\link{laplace_model}}
#' @examples
#' exact_response(y = y)
#' exact_response(y = y, entry = entry, exit = exit)
#' @export
exact_response <- function(y, entry = NULL, exit = NULL) {
  exact_arguments("exact_response")
  captured_response("exact_response", as.list(match.call())[-1L], "y", parent.frame())
}

#' Right-censored response
#'
#' Builds a response object for a response that is either observed exactly at `time` or right-censored there (only known
#' to be above `time`).
#' It is passed to the `response` argument of \code{\link{laplace_model}}.
#'
#' For event indicator \eqn{\delta_i \in \{0, 1\}} and time \eqn{t_i}, the log-likelihood contribution of row \eqn{i}
#' without `entry` or `exit` is (Tobin, 1958; Lindsey and Ryan, 1998)
#' \deqn{\ell_i(\theta) = \begin{cases} \log f(t_i; \theta), & \delta_i = 1, \\ \log P(Y_i > t_i; \theta), & \delta_i = 0, \end{cases}}
#' where \eqn{f} is the density or probability mass function of `distrib` (for a discrete distrib, \eqn{Y_i > t_i} sums
#' from the first integer above \eqn{t_i}). When `entry` (\eqn{e_i}) or `exit` (\eqn{u_i}) is given, row \eqn{i} is
#' observed only if \eqn{e_i < Y_i \le u_i} (with \eqn{e_i = -\infty} if `entry` is `NULL`, \eqn{u_i = \infty} if `exit`
#' is `NULL`, and \eqn{e_i < u_i} required), any censoring interval \eqn{(t_i, \infty)} is intersected with
#' \eqn{(e_i, u_i]}, and \eqn{\log P(e_i < Y_i \le u_i; \theta)} is subtracted (Turnbull, 1976). Because
#' \eqn{P(e_i < Y_i \le u_i; \theta)} is evaluated at each row's own parameters, random effects and mixture weights
#' describe the recorded units rather than the population before selection. \code{\link{expected_info}} cannot be used
#' with a censored response.
#'
#' @param time Unquoted name of the column for the observed or censoring time. It has no default.
#' @param event Unquoted name of the column equal to `1` when the event was seen at `time` and `0` when the response is
#'   censored above `time`. It has no default.
#' @param entry Unquoted name of a column for the excluded lower bound of the observation window \eqn{(\text{entry},
#'   \text{exit}]}, or `NULL` (the default, no lower bound).
#' @param exit Unquoted name of a column for the included upper bound of the observation window \eqn{(\text{entry},
#'   \text{exit}]}, or `NULL` (the default, no upper bound).
#'
#' @return A `laplace_response` response.
#' @references
#' Tobin, J. (1958). Estimation of relationships for limited dependent variables. *Econometrica*, 26(1), 24--36.
#' \doi{10.2307/1907382}
#'
#' Turnbull, B. W. (1976). The empirical distribution function with arbitrarily grouped, censored and truncated data.
#' *Journal of the Royal Statistical Society Series B: Statistical Methodology*, 38(3), 290--295.
#' \doi{10.1111/j.2517-6161.1976.tb01597.x}
#'
#' Lindsey, J. C. and Ryan, L. M. (1998). Tutorial in biostatistics: methods for interval-censored data. *Statistics in
#' Medicine*, 17(2), 219--238.
#' \doi{10.1002/(sici)1097-0258(19980130)17:2<219::aid-sim735>3.0.co;2-o}
#' @seealso \code{\link{left_censored_response}}, \code{\link{interval_censored_response}}, \code{\link{exact_response}},
#'   \code{\link{laplace_model}}
#' @examples
#' right_censored_response(time = time, event = died)
#' right_censored_response(time = time, event = died, entry = entry)
#' @export
right_censored_response <- function(time, event, entry = NULL, exit = NULL) {
  exact_arguments("right_censored_response")
  captured_response("right_censored_response", as.list(match.call())[-1L], c("time", "event"), parent.frame())
}

#' Left-censored response
#'
#' Builds a response object for a response that is either observed exactly at `time` or left-censored there (only known
#' to be below `time`).
#' It is passed to the `response` argument of \code{\link{laplace_model}}.
#'
#' For event indicator \eqn{\delta_i \in \{0, 1\}} and time \eqn{t_i}, the log-likelihood contribution of row \eqn{i}
#' without `entry` or `exit` is (Tobin, 1958; Lindsey and Ryan, 1998)
#' \deqn{\ell_i(\theta) = \begin{cases} \log f(t_i; \theta), & \delta_i = 1, \\ \log P(Y_i < t_i; \theta), & \delta_i = 0, \end{cases}}
#' where \eqn{f} is the density or probability mass function of `distrib` (for a discrete distrib, \eqn{Y_i < t_i} sums
#' up to the last integer below \eqn{t_i}). When `entry` (\eqn{e_i}) or `exit` (\eqn{u_i}) is given, row \eqn{i} is
#' observed only if \eqn{e_i < Y_i \le u_i} (with \eqn{e_i = -\infty} if `entry` is `NULL`, \eqn{u_i = \infty} if `exit`
#' is `NULL`, and \eqn{e_i < u_i} required), any censoring interval \eqn{(-\infty, t_i)} is intersected with
#' \eqn{(e_i, u_i]}, and \eqn{\log P(e_i < Y_i \le u_i; \theta)} is subtracted (Turnbull, 1976). Because
#' \eqn{P(e_i < Y_i \le u_i; \theta)} is evaluated at each row's own parameters, random effects and mixture weights
#' describe the recorded units rather than the population before selection. \code{\link{expected_info}} cannot be used
#' with a censored response.
#'
#' @param time Unquoted name of the column for the observed or censoring time. It has no default.
#' @param event Unquoted name of the column equal to `1` when the event was seen at `time` and `0` when the response is
#'   censored below `time`. It has no default.
#' @param entry Unquoted name of a column for the excluded lower bound of the observation window \eqn{(\text{entry},
#'   \text{exit}]}, or `NULL` (the default, no lower bound).
#' @param exit Unquoted name of a column for the included upper bound of the observation window \eqn{(\text{entry},
#'   \text{exit}]}, or `NULL` (the default, no upper bound).
#'
#' @return A `laplace_response` response.
#' @references
#' Tobin, J. (1958). Estimation of relationships for limited dependent variables. *Econometrica*, 26(1), 24--36.
#' \doi{10.2307/1907382}
#'
#' Turnbull, B. W. (1976). The empirical distribution function with arbitrarily grouped, censored and truncated data.
#' *Journal of the Royal Statistical Society Series B: Statistical Methodology*, 38(3), 290--295.
#' \doi{10.1111/j.2517-6161.1976.tb01597.x}
#'
#' Lindsey, J. C. and Ryan, L. M. (1998). Tutorial in biostatistics: methods for interval-censored data. *Statistics in
#' Medicine*, 17(2), 219--238.
#' \doi{10.1002/(sici)1097-0258(19980130)17:2<219::aid-sim735>3.0.co;2-o}
#' @seealso \code{\link{right_censored_response}}, \code{\link{interval_censored_response}}, \code{\link{exact_response}},
#'   \code{\link{laplace_model}}
#' @examples
#' left_censored_response(time = time, event = detected)
#' left_censored_response(time = time, event = detected, exit = exit)
#' @export
left_censored_response <- function(time, event, entry = NULL, exit = NULL) {
  exact_arguments("left_censored_response")
  captured_response("left_censored_response", as.list(match.call())[-1L], c("time", "event"), parent.frame())
}

#' Interval-censored response
#'
#' Builds a response object for a response that is known to lie in an interval between `lower` and `upper`.
#' It is passed to the `response` argument of \code{\link{laplace_model}}.
#'
#' For bounds \eqn{a_i = \text{lower}_i} and \eqn{b_i = \text{upper}_i} (requiring \eqn{a_i \le b_i}, not both equal to
#' \eqn{-\infty} or both to \eqn{\infty}), the log-likelihood contribution of row \eqn{i} without `entry` or `exit` is
#' (Lindsey and Ryan, 1998)
#' \deqn{\ell_i(\theta) = \begin{cases} \log f(a_i; \theta), & a_i = b_i, \\ \log P(a_i \le Y_i \le b_i; \theta), & a_i < b_i, \end{cases}}
#' where \eqn{f} is the density or probability mass function of `distrib`. When `entry` (\eqn{e_i}) or `exit` (\eqn{u_i})
#' is given, row \eqn{i} is observed only if \eqn{e_i < Y_i \le u_i} (with \eqn{e_i = -\infty} if `entry` is `NULL`,
#' \eqn{u_i = \infty} if `exit` is `NULL`, and \eqn{e_i < u_i} required), \eqn{[a_i, b_i]} is intersected with
#' \eqn{(e_i, u_i]}, and \eqn{\log P(e_i < Y_i \le u_i; \theta)} is subtracted (Turnbull, 1976). Because
#' \eqn{P(e_i < Y_i \le u_i; \theta)} is evaluated at each row's own parameters, random effects and mixture weights
#' describe the recorded units rather than the population before selection. \code{\link{expected_info}} cannot be used
#' with a censored response.
#'
#' @param lower Unquoted name of the column for the lower end of the censoring interval. It has no default.
#' @param upper Unquoted name of the column for the upper end of the censoring interval. It has no default.
#' @param entry Unquoted name of a column for the excluded lower bound of the observation window \eqn{(\text{entry},
#'   \text{exit}]}, or `NULL` (the default, no lower bound).
#' @param exit Unquoted name of a column for the included upper bound of the observation window \eqn{(\text{entry},
#'   \text{exit}]}, or `NULL` (the default, no upper bound).
#'
#' @return A `laplace_response` response.
#' @references
#' Turnbull, B. W. (1976). The empirical distribution function with arbitrarily grouped, censored and truncated data.
#' *Journal of the Royal Statistical Society Series B: Statistical Methodology*, 38(3), 290--295.
#' \doi{10.1111/j.2517-6161.1976.tb01597.x}
#'
#' Lindsey, J. C. and Ryan, L. M. (1998). Tutorial in biostatistics: methods for interval-censored data. *Statistics in
#' Medicine*, 17(2), 219--238.
#' \doi{10.1002/(sici)1097-0258(19980130)17:2<219::aid-sim735>3.0.co;2-o}
#' @seealso \code{\link{right_censored_response}}, \code{\link{left_censored_response}}, \code{\link{exact_response}},
#'   \code{\link{laplace_model}}
#' @examples
#' interval_censored_response(lower = first, upper = last)
#' interval_censored_response(lower = first, upper = last, entry = entry)
#' @export
interval_censored_response <- function(lower, upper, entry = NULL, exit = NULL) {
  exact_arguments("interval_censored_response")
  captured_response("interval_censored_response", as.list(match.call())[-1L], c("lower", "upper"), parent.frame())
}

#' Box-Cox transformed response
#'
#' Builds a response object that applies the Box-Cox power transformation with parameter `exponent` to the response
#' column `y`.
#' It is passed to the `response` argument of \code{\link{laplace_model}}.
#'
#' For positive response \eqn{y_i > 0} and exponent \eqn{\lambda_i}, the transformed value is (Box and Cox, 1964)
#' \deqn{z_i(\lambda_i) = \begin{cases} \dfrac{y_i^{\lambda_i} - 1}{\lambda_i}, & \lambda_i \ne 0, \\ \log(y_i), & \lambda_i = 0, \end{cases}}
#' and the log-likelihood contribution of row \eqn{i} includes the log-Jacobian:
#' \deqn{\ell_i(\theta, \lambda_i) = \log f\bigl(z_i(\lambda_i); \theta\bigr) + (\lambda_i - 1) \log(y_i),}
#' where \eqn{f} is the density of `distrib`. By default, `exponent` is estimated on the identity link with equation
#' `exponent ~ ...` in `formula` of \code{\link{laplace_model}}; passing a number holds it fixed. Discrete distribs,
#' values \eqn{y_i \le 0}, observation windows, truncated distribs, and point masses are refused.
#'
#' @param y Unquoted name of the response column in the data. It has no default.
#' @param exponent Fixed finite exponent \eqn{\lambda} of the Box-Cox transformation, or `NULL`. The default is `NULL`,
#'   which estimates `exponent` as a model parameter on the identity link.
#'
#' @return A `laplace_response` response.
#' @references
#' Box, G. E. P. and Cox, D. R. (1964). An analysis of transformations. *Journal of the Royal Statistical Society Series B:
#' Statistical Methodology*, 26(2), 211--243. \doi{10.1111/j.2517-6161.1964.tb00553.x}
#' @seealso \code{\link{yeo_johnson_response}} for a response that can be negative, \code{\link{box_cox_transform}},
#'   \code{\link{exact_response}}, \code{\link{laplace_model}},
#'   \code{\link{available_distribs}}
#' @examples
#' box_cox_response(y = distance)
#' box_cox_response(y = distance, exponent = 0.5)
#' @export
box_cox_response <- function(y, exponent = NULL) {
  exact_arguments("box_cox_response")
  transformed_response("box_cox_response", as.list(match.call())[-1L], exponent, parent.frame())
}

#' Yeo-Johnson transformed response
#'
#' Builds a response object that applies the Yeo-Johnson power transformation with parameter `exponent` to the response
#' column `y`, whose values can have any sign.
#' It is passed to the `response` argument of \code{\link{laplace_model}}.
#'
#' For a response \eqn{y_i} and exponent \eqn{\lambda_i}, the transformed value is (Yeo and Johnson, 2000)
#' \deqn{z_i(\lambda_i) = \begin{cases}
#'   \dfrac{(y_i + 1)^{\lambda_i} - 1}{\lambda_i}, & y_i \ge 0,\ \lambda_i \ne 0, \\
#'   \log(y_i + 1), & y_i \ge 0,\ \lambda_i = 0, \\
#'   -\dfrac{(1 - y_i)^{2 - \lambda_i} - 1}{2 - \lambda_i}, & y_i < 0,\ \lambda_i \ne 2, \\
#'   -\log(1 - y_i), & y_i < 0,\ \lambda_i = 2, \end{cases}}
#' and the log-likelihood contribution of row \eqn{i} includes the log-Jacobian:
#' \deqn{\ell_i(\theta, \lambda_i) = \log f\bigl(z_i(\lambda_i); \theta\bigr) + (\lambda_i - 1)\, \mathrm{sign}(y_i) \log(1 + |y_i|),}
#' where \eqn{f} is the density of `distrib`. An exponent of 1 leaves the response as it is. By default, `exponent` is
#' estimated on the identity link with equation `exponent ~ ...` in `formula` of \code{\link{laplace_model}}; passing a
#' number holds it fixed. Discrete distribs, observation windows, truncated distribs, and point masses are refused.
#'
#' @param y Unquoted name of the response column in the data. It has no default.
#' @param exponent Fixed finite exponent \eqn{\lambda} of the Yeo-Johnson transformation, or `NULL`. The default is
#'   `NULL`, which estimates `exponent` as a model parameter on the identity link.
#'
#' @return A `laplace_response` response.
#' @references
#' Yeo, I.-K. and Johnson, R. A. (2000). A new family of power transformations to improve normality or symmetry.
#' *Biometrika*, 87(4), 954--959. \doi{10.1093/biomet/87.4.954}
#' @seealso \code{\link{box_cox_response}}, \code{\link{yeo_johnson_transform}}, \code{\link{laplace_model}},
#'   \code{\link{available_distribs}}
#' @examples
#' yeo_johnson_response(y = change)
#' yeo_johnson_response(y = change, exponent = 0.5)
#' @export
yeo_johnson_response <- function(y, exponent = NULL) {
  exact_arguments("yeo_johnson_response")
  transformed_response("yeo_johnson_response", as.list(match.call())[-1L], exponent, parent.frame())
}

transformed_response <- function(name, given, exponent, env) {
  response <- captured_response(name, given[names(given) != "exponent"], "y", env)
  if (!is.null(exponent)) {
    response@values$exponent <- check_number(exponent, "exponent", paste0("`", name, "()`"))
  }
  response
}

# The responses with a transform whose exponent is a parameter of the model.
transformed_responses <- c("box_cox_response", "yeo_johnson_response")

captured_response <- function(name, given, required, env) {
  where <- paste0("`", name, "()`")
  for (nm in required) {
    check_required(is.null(given[[nm]]), nm, where)
  }
  given <- Filter(Negate(is.null), given)
  values <- lapply(names(given), function(nm) capture_column(given[[nm]], env, nm, where))
  response_class(name = name, values = stats::setNames(values, names(given)))
}

censored_responses <- c("right_censored_response", "left_censored_response", "interval_censored_response")

response_functions <- c("exact_response", censored_responses, transformed_responses)

# `expr` is the argument `response` of laplace_model(), as it was written.
read_response <- function(expr, env, where) {
  refuse <- function(code, sentence, remedy = NULL) {
    stop_laplace(code, sentence, remedy, where = where, argument = "response")
  }
  if (is.symbol(expr) && nzchar(as.character(expr))) {
    return(response_class(name = "column", values = list(y = list(expression = expr, environment = env))))
  }
  fn <- if (is.call(expr)) sub("^.*::", "", expr_text(expr[[1L]])) else ""
  if (fn == "c") {
    return(read_response_columns(as.list(expr)[-1L], env, refuse))
  }
  if (fn %in% response_functions) {
    refuse_unknown_arguments(names(expr)[-1L], names(formals(get(fn))), fn)
    return(eval(as.call(c(list(get(fn)), as.list(expr)[-1L])), env))
  }
  if (grepl("_response$", fn)) {
    refuse(
      "invalid_value",
      paste0("`response`: there is no `", fn, "()`."),
      paste0("The functions are ", quoted(paste0(response_functions, "()")), ".")
    )
  }
  remedy <- if (fn == "cbind") {
    paste0("Write `response = c(", paste(vapply(as.list(expr)[-1L], expr_text, character(1)), collapse = ", "), ")`.")
  }
  refuse("invalid_value", paste0("`response` must be the name of a column, not `", expr_text(expr), "`."), remedy)
}

read_response_columns <- function(elements, env, refuse) {
  for (el in elements) {
    fn <- if (is.call(el)) sub("^.*::", "", expr_text(el[[1L]])) else ""
    if (fn %in% setdiff(response_functions, censored_responses)) {
      refuse("not_available", paste0("`", fn, "()` cannot be used inside `c()` in this version."))
    }
    if (!is.symbol(el) && !(fn %in% censored_responses)) {
      refuse("invalid_value", paste0("each element of `response` must be the name of a column, not `", expr_text(el), "`."))
    }
  }
  values <- lapply(unname(elements), function(el) {
    if (is.symbol(el)) return(list(expression = el, environment = env))
    one <- read_response(el, env, "`laplace_model()`")
    if (any(c("entry", "exit") %in% names(one@values))) {
      refuse("not_available", "a response inside `c()` cannot have `entry` or `exit` in this version.")
    }
    one
  })
  columns <- response_columns(response_class(name = "columns", values = values))
  if (length(columns) < 2L) {
    refuse(
      "invalid_value",
      "`c()` in `response` needs at least two columns.",
      if (length(columns) == 1L) paste0("Write `response = ", columns, "`.")
    )
  }
  if (anyDuplicated(columns)) {
    refuse("conflict", paste0("`", columns[anyDuplicated(columns)], "` is given twice in `response`."))
  }
  response_class(name = "columns", values = values)
}

# The responses inside `c()`, each as if it were alone.
responses_inside <- function(response) {
  lapply(response@values, function(v) if (S7::S7_inherits(v, response_class)) v else response_class(name = "column", values = list(y = v)))
}

# The names of several responses: a censored one has that of its first column. NULL for one response.
response_columns <- function(response) {
  if (response@name == "columns") vapply(responses_inside(response), function(r) column_text(r@values[[1L]]), "")
}

response_text <- function(response) {
  if (response@name == "columns") {
    each <- vapply(responses_inside(response), function(r) sub(", ", " ", response_text(r), fixed = TRUE), "")
    return(paste0("(", paste(each, collapse = ", "), ")"))
  }
  if (response@name == "column") return(quoted(column_text(response@values$y)))
  kind <- c(
    exact_response = "", right_censored_response = ", right censored", left_censored_response = ", left censored",
    interval_censored_response = ", interval censored"
  )
  if (response@name %in% names(kind)) {
    columns <- vapply(response@values, function(v) paste0("`", as.character(v$expression), "`"), character(1))
    ends <- names(columns) %in% c("y", "time", "lower", "upper")
    others <- columns[!ends]
    return(paste0(
      paste(columns[ends], collapse = " to "), kind[[response@name]],
      paste0(", ", names(others), " = ", others, recycle0 = TRUE, collapse = "")
    ))
  }
  response@values$exponent <- NULL
  call_text(response)
}

# How many observations of a censored response are exact and how many are censored, in words; NULL for another response.
censoring_text <- function(response, columns) {
  if (!grepl("censored", response@name, fixed = TRUE)) return(NULL)
  y <- lapply(response@values, function(v) as.double(columns[[as.character(v$expression)]]))
  state <- switch(
    response@name,
    right_censored_response = ifelse(y$event == 1, "exact", "right censored"),
    left_censored_response = ifelse(y$event == 1, "exact", "left censored"),
    interval_censored_response = ifelse(
      y$lower == y$upper, "exact",
      ifelse(y$upper == Inf, "right censored", ifelse(y$lower == -Inf, "left censored", "interval censored"))
    )
  )
  n <- table(factor(state, levels = c("exact", "right censored", "left censored", "interval censored")))
  n <- n[n > 0L]
  if (length(n) == 1L) paste("all", names(n)) else paste(n, names(n), collapse = ", ")
}
