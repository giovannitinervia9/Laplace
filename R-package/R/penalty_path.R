# The values among which the strength of a penalty was chosen.

#' Path of a sparse penalty
#'
#' Extracts the candidate grid of penalty rates, the coefficient estimates at each candidate, and the selection criterion
#' values from a model fitted by \code{\link{laplace}}.
#'
#' The rate of a sparse penalty, such as \code{\link{lasso}}, is chosen on a grid of candidate values, from the
#' strongest to the weakest, starting each fit from the previous converged estimates (Friedman, Hastie and Tibshirani,
#' 2010).
#' For an automatic grid built from the data, the strongest rate sets all penalized coefficients to `0` (doubled at most
#' five times if needed).
#' The criterion given as `sparse_criterion` selects the converged candidate with the smallest value; ties select the
#' stronger penalty, and
#' candidates that fail to converge on all rows or in any fold are not chosen.
#' With \code{\link{aic}} it minimizes \eqn{-2 \ell(\hat{x}) + 2 \tau}, and with \code{\link{bic}} it minimizes
#' \eqn{-2 \ell(\hat{x}) + \tau \log m} (Wang, Li and Tsai, 2007), where \eqn{\ell(\hat{x})} is the conditional
#' log-likelihood, \eqn{\tau = \sum_j (P \mathcal{I})_{jj}} is the effective degrees of freedom with hyperparameters
#' treated as fixed (\eqn{\mathcal{I}} is the observed information of the log-likelihood,
#' \eqn{P = (\mathcal{I} + H_S)^{-1}} is zero for held coefficients and coefficients that the penalty sets to 0, and
#' \eqn{H_S} is the matrix of second derivatives of the penalties), and \eqn{m} is `observations` of \code{\link{bic}}
#' (or the number of rows used, or the sum of their
#' row weights).
#' With \code{\link{cv}} of \eqn{K} folds it minimizes \eqn{\sum_{k=1}^K s_k}, where \eqn{s_k} is minus twice the
#' weighted log-density summed over fold \eqn{k} from the fit without fold \eqn{k}; its standard error is
#' \eqn{\bigl(\frac{K}{K - 1} \sum_{k=1}^K (s_k - \bar{s})^2\bigr)^{1/2}}, where \eqn{\bar{s}} is the mean of the
#' \eqn{s_k}.
#'
#' @param object A model fitted by \code{\link{laplace}} that has at least one penalty rate chosen along a path. Models
#'   without a penalty path are refused.
#'
#' @return A penalty path of class `laplace_penalty_path` with slots `@strengths`, `@criterion`, `@points`, and
#'   `@coefficients`. The slot `@points` is a data frame with one row per candidate value and columns for the penalty
#'   rates, `chosen` (`TRUE` for the selected candidate), the criterion column (`bic`, `aic`, or `cv`), `se`
#'   (cross-validation standard error, only for `cv()`), `nonzero` (number of nonzero coefficients that read a candidate),
#'   `log_likelihood` (the conditional log-likelihood), and `state` (convergence state of the full-data fit). The slot
#'   `@coefficients` is a data frame with columns `point` (the row index in `@points`), `name`, and `estimate`.
#' @references
#' Friedman, J., Hastie, T. and Tibshirani, R. (2010). Regularization paths for generalized linear models via coordinate
#' descent. *Journal of Statistical Software*, 33(1), 1--22. \doi{10.18637/jss.v033.i01}
#'
#' Wang, H., Li, R. and Tsai, C. L. (2007). Tuning parameter selectors for the smoothly clipped absolute deviation method.
#' *Biometrika*, 94(3), 553--568. \doi{10.1093/biomet/asm053}
#' @seealso \code{\link{plot.laplace_penalty_path}}, \code{\link{lasso}}, \code{\link{bic}}, \code{\link{aic}},
#'   \code{\link{cv}}
#' @examples
#' \dontrun{
#' cars <- list(mpg = mtcars$mpg, X = as.matrix(mtcars[, -1]))
#' m <- laplace_model(
#'   response = mpg,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 1 + lasso(X))
#' )
#' f <- laplace(model = m, data = cars, sparse_criterion = cv(nfolds = 10))
#' path <- penalty_path(object = f)
#' path@points
#' }
#' @export
penalty_path <- function(object) {
  exact_arguments("penalty_path")
  where <- "`penalty_path()`"
  check_required(missing(object), "object", where)
  check_object(object, fit_class, "object", where, "laplace()")
  t <- ask_fit(object, "selection", where = where)
  table <- t$candidates
  if (nrow(table) == 0L) {
    stop_laplace("not_applicable", "the model has no term that chooses its penalty on a path, such as `lasso()`.", where = where, argument = "object")
  }
  hyper <- ask_fit(object, "hyperparameters", where = where)$hyperparameters
  in_library <- apply(hyper[c("equation", "term", "name")], 1L, function(x) paste(x[nzchar(x)], collapse = ", "))
  in_library <- ifelse(nzchar(hyper$shared_name), hyper$shared_name, in_library)
  strengths <- names(table)[seq_len(match("chosen", names(table)) - 1L)]
  at <- match(strengths, in_library)
  if (anyNA(at)) no_name("the hyperparameter `", strengths[is.na(at)][1L], "`")
  names(table)[seq_along(strengths)] <- vapply(at, function(i) hyperparameter_rows(hyper[i, ], object@names)$name[1L], "")
  rule <- object@options$sparse_criterion@name
  points <- cbind(
    table[seq_along(strengths)], chosen = table$chosen == 1, stats::setNames(table["rule_value"], rule),
    if (!is.null(table$rule_standard_error)) data.frame(se = table$rule_standard_error), table[c("nonzero", "log_likelihood", "state")]
  )
  path_class(
    strengths = names(table)[seq_along(strengths)], criterion = rule, points = points,
    coefficients = data.frame(
      point = as.integer(t$coefficients$candidate), name = coefficient_paths(t$coefficients, object@names),
      estimate = t$coefficients$estimate
    )
  )
}

S7::method(print, path_class) <- function(x, ...) {
  p <- x@points
  cat("Path of ", paste0("`", x@strengths, "`", collapse = " and "), ", ", counted(nrow(p), "point"), ", chosen by ", x@criterion, "()\n", sep = "")
  p <- p[p$chosen, ][1L, ]
  words <- c(nonzero = "nonzero coefficients", log_likelihood = "log-likelihood")
  names <- setdiff(names(p), c("chosen", "se", "state"))
  digits <- ifelse(names %in% x@strengths, 4L, 7L)
  numbers <- vapply(seq_along(names), function(i) decimals(p[[names[i]]], digits[i]), "")
  if (!is.null(p$se) && !is.na(p$se)) {
    at <- match(x@criterion, names)
    numbers[at] <- paste0(numbers[at], " (se ", decimals(p$se, 4L), ")")
  }
  cat("", paste0("  ", format(ifelse(names %in% names(words), words[names], names)), "  ", numbers), sep = "\n")
  if (p$state != "converged") cat("  state: ", p$state, "\n", sep = "")
  invisible(x)
}

#' Plot a penalty path
#'
#' Draws the penalized coefficient paths and the selection criterion curve along one penalty rate from a
#' \code{\link{penalty_path}} object using ggplot2, and returns the plot invisibly.
#'
#' The left panel plots the estimated penalized coefficients and the right panel plots the selection criterion along the
#' regularization path (Friedman, Hastie and Tibshirani, 2010).
#' When several penalty rates were chosen together, the other rates are held at their chosen values.
#' A dashed vertical line marks the chosen value.
#' When `cv()` was used, vertical bars show the criterion value plus and minus one cross-validation standard error.
#' The horizontal axis uses a logarithmic scale when all plotted rates are positive and their maximum exceeds ten times
#' their minimum.
#' A legend is shown when at most ten coefficients are plotted.
#'
#' @section Usage:
#' ```r
#' plot(x, ..., along = NULL)
#' ```
#'
#' @param x A penalty path returned by \code{\link{penalty_path}}.
#' @param ... Additional arguments, which are not used. An argument here is an error.
#' @param along Name of the penalty rate on the horizontal axis, or `NULL`, which uses the first rate in `x@strengths`.
#'   Names outside `x@strengths` are refused.
#'
#' @return The ggplot2 plot object, returned invisibly.
#' @references
#' Friedman, J., Hastie, T. and Tibshirani, R. (2010). Regularization paths for generalized linear models via coordinate
#' descent. *Journal of Statistical Software*, 33(1), 1--22. \doi{10.18637/jss.v033.i01}
#' @seealso \code{\link{penalty_path}}, \code{\link{lasso}}, \code{\link{bic}}, \code{\link{aic}}, \code{\link{cv}}
#' @examples
#' \dontrun{
#' cars <- list(mpg = mtcars$mpg, X = as.matrix(mtcars[, -1]))
#' m <- laplace_model(
#'   response = mpg,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 1 + lasso(X))
#' )
#' f <- laplace(model = m, data = cars, sparse_criterion = cv(nfolds = 10))
#' path <- penalty_path(object = f)
#' plot(x = path)
#' plot(x = path, along = "mu:lasso(X):lambda")
#' }
#' @name plot.laplace_penalty_path
S7::method(plot, path_class) <- function(x, y, ..., along = NULL) {
  refuse_dots("plot()", ...)
  along <- along %||% x@strengths[1L]
  if (!is.character(along) || length(along) != 1L || !(along %in% x@strengths)) {
    stop_laplace("unknown_name", paste0("`along` must be one of ", quoted(x@strengths), "."), where = "`plot()`", argument = "along")
  }
  p <- x@points
  chosen <- p[p$chosen, ]
  # the others at the value that was chosen, which is one of those of the path
  keep <- Reduce(`&`, lapply(setdiff(x@strengths, along), function(nm) p[[nm]] == chosen[[nm]]), rep(TRUE, nrow(p)))
  rows <- which(keep)[order(p[[along]][keep])]
  panels <- c("coefficients", paste0(x@criterion, "()"))
  in_panel <- function(i, d) cbind(d, panel = factor(panels[i], levels = panels))
  b <- x@coefficients[x@coefficients$point %in% rows, ]
  b <- in_panel(1L, data.frame(at = p[[along]][b$point], value = b$estimate, name = factor(b$name, levels = unique(b$name))))
  rule <- in_panel(2L, data.frame(at = p[[along]][rows], value = p[[x@criterion]][rows], se = if (is.null(p$se)) 0 else p$se[rows]))
  at <- rule$at
  out <- ggplot2::ggplot(b, ggplot2::aes(x = .data$at, y = .data$value)) +
    ggplot2::geom_line(ggplot2::aes(colour = .data$name), show.legend = nlevels(b$name) <= 10L) +
    ggplot2::geom_linerange(ggplot2::aes(ymin = .data$value - .data$se, ymax = .data$value + .data$se), data = rule, colour = draw_blue) +
    ggplot2::geom_point(data = rule, colour = draw_blue) +
    ggplot2::geom_vline(xintercept = chosen[[along]], linetype = "dashed") +
    ggplot2::facet_wrap(ggplot2::vars(.data$panel), nrow = 1L, scales = "free_y") +
    ggplot2::labs(x = along, y = NULL, colour = NULL) + draw_theme()
  if (all(at > 0) && max(at) / min(at) > 10) out <- out + ggplot2::scale_x_log10()
  show_plot(out)
}
