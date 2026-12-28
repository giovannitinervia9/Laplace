#' Summary of a model fit
#'
#' Computes estimates, standard errors, Wald tests, and confidence intervals for a model fitted by \code{\link{laplace}}.
#'
#' In the summary tables, `wald` is \eqn{z = \hat{\theta} / \mathrm{se}(\hat{\theta})} for testing
#' \eqn{H_0: \theta = 0}, and `p` is \eqn{2 \Phi(-|z|)}, where \eqn{\Phi} is the standard normal cumulative distribution
#' function (Wald, 1943).
#' Both `wald` and `p` are `NA` where a test against `0` does not apply: for penalized coefficients, hyperparameters, and
#' break-point position intercepts (or when `se` is `NA`).
#' For an unpenalized coefficient, the confidence interval is \eqn{\hat{\theta} \pm z_{(1 + \mathrm{level})/2}\,
#' \mathrm{se}(\hat{\theta})} on the equation scale, where \eqn{z_q = \Phi^{-1}(q)}; penalized coefficients have `NA`
#' for `lower` and `upper`.
#' For a hyperparameter, the same Wald interval is formed on the logarithm scale (transformed back by \eqn{\exp}) for
#' positive parameters, on the hyperbolic arctangent scale (transformed back by \eqn{\tanh}) for correlations, or by
#' \code{\link{confint.laplace_fit}} for other hyperparameters.
#' With `covariance = full_covariance()`, coefficient standard errors come from \eqn{P + J W J^\top} to account for the
#' uncertainty of estimated hyperparameters (Wood, Pya and Säfken, 2016); with `conditional_covariance()`, they come from
#' \eqn{P} alone and treat hyperparameters as known.
#' Printed output also shows `edf`, the effective degrees of freedom of each penalized term with the hyperparameters
#' treated as fixed (Hodges and Sargent, 2001).
#' For a term \eqn{t}, \eqn{\mathrm{edf}_t = \sum_{j \in t} (P \mathcal{I})_{jj}} (or
#' \eqn{\sum_{j \in t} (J W J^\top \mathcal{I})_{jj}} when the coefficients of the term are estimated together with the
#' hyperparameters), where \eqn{\mathcal{I}} is the observed information of the log-likelihood,
#' \eqn{P = (\mathcal{I} + H_S)^{-1}} (zero for held coefficients and for coefficients that a sparse penalty sets to 0),
#' \eqn{H_S} is the matrix of second derivatives of the penalties, \eqn{W} is the covariance matrix of the estimated
#' hyperparameters and of the coefficients estimated together with them, and \eqn{J} is the derivative of the other
#' coefficients with respect to them.
#' Break-point models omit `edf`.
#' For a stationary \code{\link{hidden_markov_distrib}} model, printed output also shows the transition probability matrix.
#' For a vector response whose correlations are the same at every row, printed output also shows the correlation of each
#' pair of responses, with its standard error and interval; so it does for the random effects of a term or of a block with
#' three columns or more.
#' A correlation matrix of three columns or more is estimated through numbers such as `correlation[1]`: beside each one is
#' the pair of columns that it joins. From the third column on it is the partial correlation of the pair, given the columns
#' named after `given`.
#'
#' @section Usage:
#' ```r
#' summary(object, ..., level = 0.95, covariance = full_covariance())
#' ```
#'
#' @param object A model fitted by \code{\link{laplace}}.
#' @param ... Additional arguments, which are not used. An argument here is an error.
#' @param level Probability level of the confidence intervals, strictly between `0` and `1`.
#' @param covariance Result of \code{\link{full_covariance}} or \code{\link{conditional_covariance}}.
#'   `full_covariance()` uses \eqn{P + J W J^\top} for coefficient standard errors; `conditional_covariance()` uses
#'   \eqn{P} and leaves standard errors of coefficients estimated together with the hyperparameters as `NA`.
#'   Hyperparameter standard errors always come from \eqn{W}.
#'
#' @return A model summary of class `laplace_summary` with slots `@coefficients`, `@hyperparameters`, `@level`, and
#'   `@lines`.
#'   The slots `@coefficients` and `@hyperparameters` are data frames with columns `name`, `estimate`, `se`, `wald`, `p`,
#'   `lower`, `upper`, and `state`. For coefficients, `state` is `"estimated"`, `"held"`, `"at_kink"` (set to 0 by a
#'   sparse penalty), `"boundary"`, or `"left_out"`; for hyperparameters, it is `"estimated"`, `"held"`, `"chosen"`, or `"boundary"`.
#' @references
#' Wald, A. (1943). Tests of statistical hypotheses concerning several parameters when the number of observations is
#' large. *Transactions of the American Mathematical Society*, 54(3), 426--482. \doi{10.1090/s0002-9947-1943-0012401-3}
#'
#' Hodges, J. S. and Sargent, D. J. (2001). Counting degrees of freedom in hierarchical and other richly-parameterised
#' models. *Biometrika*, 88(2), 367--379. \doi{10.1093/biomet/88.2.367}
#'
#' Wood, S. N., Pya, N. and Säfken, B. (2016). Smoothing parameter and model selection for general smooth models. *Journal
#' of the American Statistical Association*, 111(516), 1548--1563. \doi{10.1080/01621459.2016.1180986}
#' @seealso \code{\link{coef.laplace_fit}}, \code{\link{vcov.laplace_fit}}, \code{\link{confint.laplace_fit}},
#'   \code{\link{convergence}}, \code{\link{full_covariance}}
#' @examples
#' \dontrun{
#' m <- laplace_model(
#'   response = weight,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 1 + Time + random(1 | Chick))
#' )
#' f <- laplace(model = m, data = ChickWeight)
#' summary(object = f)
#' summary(object = f, level = 0.9, covariance = conditional_covariance())
#' }
#' @name summary.laplace_fit
S7::method(summary, fit_class) <- function(object, ..., level = 0.95, covariance = full_covariance()) {
  refuse_dots("summary()", ...)
  level <- check_number(level, "level", "`summary()`", lower = 0, upper = 1, closed = FALSE)
  check_object(covariance, covariance_class, "covariance", "`summary()`", "conditional_covariance()")
  ended <- convergence(object)
  values <- fit_values(object, if (covariance@name == "conditional_covariance") "conditional")
  values$table <- TRUE
  values$edf <- effective_degrees(object)
  values$coefficients <- with_tests(values$coefficients, object, level)
  values$hyper <- with_intervals(values$hyper, level)
  # a number that the library estimates on another scale, such as the degrees of freedom of a Student t
  if (ended@state != "not_converged" && any(is.finite(values$hyper$se) & is.na(values$hyper$lower))) {
    ends <- confint(object, parm = values$hyper$name[values$hyper$state == "estimated"], level = level)
    at <- match(ends$parameter, values$hyper$name)
    values$hyper[at, c("lower", "upper")] <- ends[c("lower", "upper")]
  }
  columns <- c("name", "estimate", "se", "wald", "p", "lower", "upper", "state")
  written <- values$coefficients[!is_smooth_or_effect(values$coefficients, object), columns]
  rownames(written) <- NULL
  likelihood <- if (ended@state != "not_converged") logLik(object)
  summary_class(
    coefficients = written, hyperparameters = values$hyper[columns], level = level,
    lines = c(
      fit_head(object, ended), fit_blocks(object, values, function(rows) format_table_rows(rows, values)),
      transition_lines(object), if (ended@state != "not_converged") {
        c(effect_correlation_lines(object, level), correlation_lines(object, level, covariance))
      }, "",
      if (!is.null(likelihood)) utils::capture.output(print(likelihood)),
      paste("fitted in", seconds_text(ended@seconds))
    )
  )
}

# The matrix of a chain of hidden states, when it is the same at every row.
transition_lines <- function(f) {
  if (f@data$model@distrib@name != "hidden_markov" || has_varying_transitions(f)) return(NULL)
  p <- transition_probabilities(f)
  names(dimnames(p)) <- NULL
  c("", "transition probabilities (row: state now, column: next state)",
    paste0("  ", utils::capture.output(print(p, digits = 4))))
}

# The correlations of the responses two by two, when they are the same at every row.
correlation_lines <- function(f, level, covariance) {
  if (length(response_columns(f@data$model@response)) < 2L) return(NULL)
  what <- correlation_values()
  every <- tryCatch(fitted(f, what = what), laplace_error = function(e) NULL)
  if (is.null(every) || ncol(every) == 0L || any(vapply(every, function(x) anyNA(x) || diff(range(x)) > 1e-12, TRUE))) {
    return(NULL)
  }
  t <- suppressWarnings(predict(f, what = what, interval = confidence_interval(level = level, covariance = covariance)))[1L, ]
  cells <- lapply(c(estimate = "", se = ".se", lower = ".lower", upper = ".upper"), function(end) unlist(t[paste0(names(every), end)]))
  pair_table("correlations of the responses", sub("^correlation\\((.*)\\)$", "\\1", names(every)), cells)
}

# The correlations of the effects two by two, for each term or block with three columns or more: the rows above have the
# numbers through which they are estimated.
effect_correlation_lines <- function(f, level) {
  t <- tryCatch(ask_fit(f, "correlations")$correlations, laplace_error = function(e) NULL)
  t <- t[nzchar(t$term), ]
  if (NROW(t) == 0L) return(NULL)
  path <- unname(f@names$terms[term_key(t$equation, t$term)])
  path[is.na(path)] <- t$term[is.na(path)]
  z <- stats::qnorm((1 + level) / 2) * t$standard_error / (1 - t$estimate^2)
  pairs <- paste0(sub("^1$", "(Intercept)", t$first), ", ", sub("^1$", "(Intercept)", t$second))
  unlist(lapply(split(seq_along(path), factor(path, unique(path))), function(i) {
    if (length(i) < 3L) return(NULL)
    r <- t$estimate[i]
    cells <- list(estimate = r, se = t$standard_error[i], lower = tanh(atanh(r) - z[i]), upper = tanh(atanh(r) + z[i]))
    pair_table(paste0("correlations of the effects of `", path[i[1L]], "`"), pairs[i], cells, trimws(said_of_state(t$state[i])))
  }), use.names = FALSE)
}

# A title and a line for each pair of columns.
pair_table <- function(title, pairs, cells, said = "") {
  cells <- Map(function(x, nm) {
    text <- trimws(format(x, digits = 4L))
    text[is.na(x)] <- ""
    format(c(nm, text), justify = "right")
  }, cells, names(cells))
  c("", title, sub(" +$", "", paste0("  ", do.call(paste, c(list(format(c("", pairs))), cells, list(c("", said)), sep = "  ")))))
}

S7::method(print, summary_class) <- function(x, ...) {
  cat(x@lines, sep = "\n")
  invisible(x)
}

# The effective degrees of freedom of each term that has a penalty, by its path.
effective_degrees <- function(f) {
  # the library has none for a model with break-points, and says so
  t <- tryCatch(ask_fit(f, "degrees_of_freedom")$degrees_of_freedom, laplace_error_not_applicable = function(e) NULL)
  if (is.null(t)) {
    return(numeric(0))
  }
  path <- f@names$terms[term_key(t$equation, t$term)]
  use <- !is.na(path) & !is.na(t$degrees_of_freedom)
  stats::setNames(t$degrees_of_freedom[use], path[use])
}

with_tests <- function(rows, f, level) {
  z <- stats::qnorm((1 + level) / 2)
  rows$wald <- rows$p <- rows$lower <- rows$upper <- NA_real_
  free <- !nzchar(rows$owner) & is.finite(rows$se) & rows$se > 0
  rows$lower[free] <- rows$estimate[free] - z * rows$se[free]
  rows$upper[free] <- rows$estimate[free] + z * rows$se[free]
  tested <- free & !grepl(":psi\\[[0-9]+\\]:\\(Intercept\\)$", rows$name)
  rows$wald[tested] <- rows$estimate[tested] / rows$se[tested]
  rows$p[tested] <- 2 * stats::pnorm(-abs(rows$wald[tested]))
  rows
}

# The library estimates a positive number by its logarithm and a correlation of two effects by its hyperbolic arctangent.
with_intervals <- function(rows, level) {
  z <- stats::qnorm((1 + level) / 2)
  rows$wald <- rows$p <- rows$lower <- rows$upper <- rep(NA_real_, nrow(rows))
  for (back in list(exp, tanh)) {
    use <- is.finite(rows$free_se) & abs(back(rows$free_estimate) - rows$estimate) <= 1e-8 * abs(rows$estimate)
    use <- use & !is.na(use) & is.na(rows$lower)
    rows$lower[use] <- back(rows$free_estimate[use] - z * rows$free_se[use])
    rows$upper[use] <- back(rows$free_estimate[use] + z * rows$free_se[use])
  }
  rows
}

# The rows of an equation with their numbers in columns.
format_table_rows <- function(rows, values) {
  left <- paste0(strrep(" ", rows$indent), rows$left)
  has <- !is.na(rows$at) | !is.na(rows$from)
  if (!any(has)) {
    return(format_print_rows(rows))
  }
  columns <- c("estimate", "se", "wald", "p", "lower", "upper")
  numbers <- lapply(columns, function(nm) {
    vapply(which(has), function(i) as.numeric(values[[rows$from[i]]][[nm]][rows$at[i]]), 0)
  })
  names(numbers) <- columns
  # the smoothing parameters, often very small, have their own number of decimals
  strength <- startsWith(rows$left[has], "lambda")
  cells <- lapply(columns, function(nm) {
    x <- numbers[[nm]]
    out <- character(length(x))
    for (g in split(seq_along(x), strength)) {
      out[g] <- if (nm == "p") format.pval(x[g], digits = 2L, eps = 1e-16) else format(x[g], digits = if (nm == "wald") 3L else 4L)
    }
    out <- trimws(out)
    out[is.na(x)] <- if (nm == "estimate") "NA" else ""
    format(c(nm, out), justify = "right")
  })
  table <- do.call(paste, c(cells, sep = "  "))
  text <- ifelse(is.na(rows$text), "", rows$text)
  width <- max(nchar(left[has | nzchar(text)])) + 2L
  pad <- function(x) paste0(x, strrep(" ", pmax(0L, width - nchar(x))))
  out <- ifelse(nzchar(text), paste0(pad(left), text), left)
  out[has] <- paste0(pad(left[has]), table[-1L], ifelse(nzchar(text[has]), paste0("  ", text[has]), ""))
  out <- c(out[1L], paste0(strrep(" ", width), table[1L]), out[-1L])
  sub(" +$", "", out)
}
