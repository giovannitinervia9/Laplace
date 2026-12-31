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
#' Draws the coefficients of each penalized term and the selection criterion along the rate of its penalty, from a
#' \code{\link{penalty_path}} object, using ggplot2. It returns the plot invisibly.
#'
#' Each term has one row of two plots, along its rate \eqn{\lambda} (Friedman, Hastie and Tibshirani, 2010). The rates of the
#' other terms are held at their chosen values.
#'
#' The left plot has the coefficients and a vertical line at the chosen \eqn{\lambda}. The coefficients that are not `0`
#' there are coloured and have their names. When they are more than six, the six largest in absolute value are coloured.
#' The names of the others are below the plot. The coefficients that are `0` at the chosen \eqn{\lambda} are grey.
#'
#' The right plot has the criterion, and a larger point at the chosen value.
#' When the term chose a second rate too, such as `alpha` of \code{\link{enet}}, the left plot holds it at its chosen
#' value. The right plot has one line for each of its values, with a colour from green for the smallest to violet for the
#' largest. The line of the chosen value is black.
#' With \code{\link{cv}}, a grey band shows the criterion plus and minus one cross-validation standard error, for the line of
#' the chosen value.
#' The vertical axis ends a little above the criterion at the strongest penalty. When some values are above this end, a note
#' below the plot says so. A fit that did not converge has no value of the criterion: its line has a gap there, and a note gives
#' the number of these fits.
#'
#' The horizontal axis is logarithmic when the largest value of the rate is more than ten times the smallest.
#'
#' @section Usage:
#' ```r
#' plot(x, ..., along = NULL)
#' ```
#'
#' @param x A penalty path returned by \code{\link{penalty_path}}.
#' @param ... Additional arguments, which are not used. An argument here is an error.
#' @param along Name of one rate in `x@strengths`, which draws only the term of that rate, or `NULL` (the default), which
#'   draws all the terms. Names outside `x@strengths` are refused.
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
  if (!is.null(along) && (!is.character(along) || length(along) != 1L || !(along %in% x@strengths))) {
    stop_laplace("unknown_name", paste0("`along` must be one of ", quoted(x@strengths), "."), where = "`plot()`", argument = "along")
  }
  terms <- sub(":[^:]*$", "", x@strengths)
  # in the order of the model
  each <- unique(terms)
  each <- each[order(vapply(each, function(term) match(TRUE, startsWith(x@coefficients$name, paste0(term, ":"))), 1L))]
  drawn <- lapply(if (is.null(along)) each else terms[x@strengths == along], function(term) {
    own <- x@strengths[terms == term]
    # lambda is on the axis and the other rate, alpha of `enet()`, makes the lines
    rate <- own[order(own_name(own) != "lambda")][1L]
    draw_path(x, term, rate, setdiff(own, rate), others = unique(terms[terms != term]))
  })
  show_plot(if (length(drawn) == 1L) drawn[[1L]] else patchwork::wrap_plots(drawn, ncol = 1L))
}

# One term of a penalty path: its coefficients and the criterion along one rate, with the rates of the other terms at the chosen values.
draw_path <- function(x, term, along, second, others) {
  p <- x@points
  chosen <- p[p$chosen, ][1L, ]
  keep <- Reduce(`&`, lapply(setdiff(x@strengths, c(along, second)), function(nm) p[[nm]] == chosen[[nm]]), rep(TRUE, nrow(p)))
  line <- if (length(second) > 0L) p[[second[1L]]] else rep(1, nrow(p))
  on_line <- line == (if (length(second) > 0L) chosen[[second[1L]]] else 1)

  b <- x@coefficients[x@coefficients$point %in% which(keep & on_line), ]
  own <- startsWith(b$name, paste0(term, ":"))
  # a rate shared by several terms has a name of its own: its coefficients are those of no other term
  if (!any(own)) own <- !Reduce(`|`, lapply(others, function(nm) startsWith(b$name, paste0(nm, ":"))), rep(FALSE, nrow(b)))
  b <- b[own, ]
  b$at <- p[[along]][b$point]
  inside <- b[p$chosen[b$point] & b$estimate != 0, ]
  inside <- inside$name[order(-abs(inside$estimate))]
  coloured <- utils::head(inside, 6L)
  first <- b[b$at == min(b$at) & b$name %in% coloured, ]
  first$place <- spread(first$estimate, 0.075 * diff(range(b$estimate)))
  short <- function(name) if (all(startsWith(name, paste0(term, ":")))) substring(name, nchar(term) + 2L) else name
  below <- if (length(inside) == 0L) {
    "no coefficient of this term is in the model"
  } else if (length(inside) > 6L) {
    paste(strwrap(paste("also in the model:", paste(short(inside[-(1:6)]), collapse = ", ")), width = 70L), collapse = "\n")
  }

  symbol <- function(name) if (own_name(name) %in% c("lambda", "alpha", "gamma", "sigma")) str2lang(own_name(name)) else own_name(name)
  at <- p[[along]][keep]
  far <- all(at > 0) && max(at) / min(at) > 10
  axis <- function(left) {
    room <- ggplot2::expansion(mult = c(left, 0.03))
    if (far) ggplot2::scale_x_log10(expand = room, labels = plain_number) else ggplot2::scale_x_continuous(expand = room)
  }
  coefficients <- ggplot2::ggplot(b, ggplot2::aes(x = .data$at, y = .data$estimate, group = .data$name)) +
    ggplot2::geom_vline(xintercept = chosen[[along]], colour = "grey25") + ggplot2::geom_hline(yintercept = 0, linetype = "dotted") +
    ggplot2::geom_line(data = b[!(b$name %in% coloured), ], colour = "grey70", linewidth = 0.4) +
    ggplot2::geom_line(ggplot2::aes(colour = .data$name), data = b[b$name %in% coloured, ], linewidth = 0.9, show.legend = FALSE) +
    ggplot2::geom_text(ggplot2::aes(y = .data$place, label = short(.data$name)), data = first, hjust = 1.15, size = 3.2, colour = "grey20") +
    (if (length(coloured) > 0L) ggplot2::scale_colour_manual(values = colours_of(coloured))) + axis(0.14) +
    ggplot2::labs(
      x = symbol(along), y = "coefficient", title = term, caption = below,
      subtitle = if (length(second) > 0L) bquote(.(symbol(second[1L])) == .(signif(chosen[[second[1L]]], 3L)))
    ) + draw_theme()

  r <- data.frame(at = p[[along]], value = p[[x@criterion]], se = if (is.null(p$se)) NA_real_ else p$se, line = line)[keep, ]
  r <- r[order(r$line, r$at), ]
  own_line <- r[r$line == line[p$chosen][1L], ]
  # one line far above the others would press them together: the plot ends a little above the strongest penalty
  low <- min(r$value, own_line$value - own_line$se, na.rm = TRUE)
  high <- max(own_line$value, r$value[r$at == max(r$at)], na.rm = TRUE)
  high <- min(max(r$value, na.rm = TRUE), high + 0.1 * (high - low))
  ink <- if (length(second) > 0L) "black" else draw_blue
  notes <- c(
    if (any(r$value > high, na.rm = TRUE)) paste("some values of", x@criterion, "are above the plot"),
    if (anyNA(r$value)) paste(sum(is.na(r$value)), "of", nrow(r), "fits did not converge")
  )
  criterion <- ggplot2::ggplot(r, ggplot2::aes(x = .data$at, y = .data$value, group = .data$line)) +
    (if (!all(is.na(own_line$se))) {
      ggplot2::geom_ribbon(ggplot2::aes(ymin = .data$value - .data$se, ymax = .data$value + .data$se), data = own_line, fill = "grey75", alpha = 0.45, na.rm = TRUE)
    }) +
    (if (length(second) > 0L) list(
      ggplot2::geom_line(ggplot2::aes(colour = .data$line), linewidth = 0.5, na.rm = TRUE),
      ggplot2::scale_colour_gradient(low = "#7fd0a0", high = "#7b3fb5"),
      ggplot2::labs(colour = symbol(second[1L]))
    ) else ggplot2::geom_vline(xintercept = chosen[[along]], colour = "grey25")) +
    ggplot2::geom_line(data = own_line, colour = ink, linewidth = if (length(second) > 0L) 1.1 else 0.5, na.rm = TRUE) +
    (if (length(second) == 0L) ggplot2::geom_point(colour = ink, size = 1.1, na.rm = TRUE)) +
    ggplot2::annotate("point", x = chosen[[along]], y = chosen[[x@criterion]], colour = ink, size = 2.6) +
    ggplot2::coord_cartesian(ylim = c(low, high)) + axis(0.03) +
    ggplot2::labs(
      x = symbol(along), y = x@criterion,
      caption = if (length(notes) > 0L) paste(notes, collapse = "\n")
    ) + draw_theme() + (if (length(second) > 0L) wide_legend())
  coefficients + criterion
}

# Moves values apart until two neighbours are at least `gap` from each other, so that their names do not cover each other.
spread <- function(y, gap) {
  o <- order(y)
  z <- y[o]
  for (turn in 1:200) {
    close <- which(diff(z) < gap * 0.999)
    if (length(close) == 0L) break
    for (i in close) z[c(i, i + 1L)] <- mean(z[c(i, i + 1L)]) + c(-0.5, 0.5) * gap
  }
  y[o] <- z
  y
}
