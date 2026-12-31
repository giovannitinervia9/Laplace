#' Linear combinations of coefficients
#'
#' Estimates linear combinations of coefficients of a model fitted by \code{\link{laplace}}, computes their Wald
#' statistics, p-values, and confidence intervals, and tests whether all combinations are simultaneously zero.
#'
#' Let \eqn{\hat{b}} be the vector of coefficient estimates from \code{\link{coef.laplace_fit}} with `all = TRUE`, and let
#' \eqn{V} be their covariance matrix from \code{\link{vcov.laplace_fit}} for the chosen `covariance`.
#' Coefficients are on the link scale of their equation.
#' Coefficients of smooths and random effects of groups can appear in a combination, whereas hyperparameters (smoothing
#' parameters, standard deviations of random effects, and other penalty parameters) cannot.
#' The coefficients of the equation of a hyperparameter can appear, but not together with random effects, coefficients of
#' smooths or, after \code{\link{reml}}, coefficients of the mean.
#' A coefficient held by `fixed` in \code{\link{laplace_model}} enters with its held value and zero variance and
#' covariance.
#' A coefficient left out because its column is a linear combination of earlier columns has no estimate and is refused.
#' A combination that includes a coefficient without a standard error has no standard error either.
#' A combination that adds coefficients that go to infinity (state `"to_plus_infinity"` or `"to_minus_infinity"` in
#' \code{\link{summary.laplace_fit}}) has a standard error only when its sum is finite.
#' For example, if the first level of a factor has only zero counts, the intercept and the coefficients of the other
#' levels go to infinity, while the intercept plus the coefficient of a level is finite.
#'
#' For a combination with weight vector \eqn{w}, where omitted coefficients have weight `0`, the estimate is
#' \eqn{\hat{\theta} = w^\top \hat{b}} and the standard error is \eqn{\mathrm{se} = \sqrt{w^\top V w}}.
#' Let \eqn{b} be the true coefficient vector, and let \eqn{\Phi} be the standard normal cumulative distribution function.
#' For testing \eqn{H_0: w^\top b = 0}, the Wald statistic is \eqn{z = \hat{\theta} / \mathrm{se}} and the two-sided
#' p-value is \eqn{2 \Phi(-|z|)} (Wald, 1943).
#' Let \eqn{z_q = \Phi^{-1}(q)} be the standard normal quantile at probability \eqn{q}.
#' At confidence level `level`, the confidence interval is \eqn{\hat{\theta} \pm z_{(1 + \mathrm{level}) / 2}\, \mathrm{se}}.
#' When `se` is `0` or `NA`, `wald` and `p` are `NA`.
#' The p-values of the rows are not adjusted for the number of combinations.
#'
#' Let \eqn{W} be the matrix whose rows are the weight vectors of the combinations.
#' For the joint test of \eqn{H_0: W b = 0}, let \eqn{W_{\mathrm{ind}}} keep a maximal subset of rows of \eqn{W} that are
#' linearly independent under \eqn{V}, so that \eqn{W_{\mathrm{ind}} V W_{\mathrm{ind}}^\top} is nonsingular.
#' Let `df` be the number of rows in \eqn{W_{\mathrm{ind}}} (the number of combinations that do not follow from the others).
#' The joint Wald statistic is
#' \deqn{X^2 = (W_{\mathrm{ind}} \hat{b})^\top \bigl(W_{\mathrm{ind}} V W_{\mathrm{ind}}^\top\bigr)^{-1}
#'   (W_{\mathrm{ind}} \hat{b})}
#' (Wald, 1943), which is compared with a \eqn{\chi^2_{\mathrm{df}}} distribution.
#' When any combination has zero variance or a variance that could not be computed, `wald`, `df`, and `p` in `@joint`
#' are `NA`.
#' When there is more than one combination and `wald` in `@joint` is not `NA`, `print()` shows the joint test under the
#' table.
#'
#' @param object A model fitted by \code{\link{laplace}}. A fit that did not converge is refused.
#' @param combinations A list of named numeric vectors, or a single named numeric vector that is treated as a list of
#'   one. Inside each vector, the names match names from \code{\link{coef.laplace_fit}} with `all = TRUE` (spaces are
#'   ignored), and the numbers are the weights (omitted coefficients have weight `0`). List names become row names of
#'   `@table`, while unnamed elements show the combination. Vectors whose weights are all `0`, a coefficient written
#'   twice in one vector, and hyperparameter names are refused.
#' @param level Confidence level for the intervals, a finite number strictly between `0` and `1`.
#' @param covariance An object from \code{\link{full_covariance}} or \code{\link{conditional_covariance}}. The default is
#'   `full_covariance()`, which adds the uncertainty of the standard deviations of the random effects, the smoothing
#'   parameters, and the other hyperparameters. With `conditional_covariance()`, those hyperparameters are treated as known,
#'   and any combination that assigns a nonzero weight to a coefficient that is estimated together with them (such as an
#'   unpenalized coefficient under \code{\link{ml}}) is refused.
#'
#' @return A `laplace_linear_combination` object with slots:
#' - `@table`: a data frame with one row for each combination and columns `estimate`, `se`, `wald`, `p`, `lower`, and
#'   `upper`.
#' - `@joint`: a one-row data frame with columns `wald`, `df`, and `p` for the test that all combinations are zero.
#' @references
#' Wald, A. (1943). Tests of statistical hypotheses concerning several parameters when the number of observations is
#'   large. *Transactions of the American Mathematical Society*, 54(3), 426--482. \doi{10.1090/s0002-9947-1943-0012401-3}
#' @seealso \code{\link{coef.laplace_fit}}, \code{\link{vcov.laplace_fit}}, \code{\link{confint.laplace_fit}},
#'   \code{\link{anova.laplace_fit}}, \code{\link{full_covariance}}
#' @examples
#' \dontrun{
#' m <- laplace_model(
#'   response = weight,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 1 + Time + Diet + random(1 | Chick))
#' )
#' f <- laplace(model = m, data = ChickWeight, outer_criterion = reml())
#' linear_combination(
#'   object = f,
#'   combinations = list(
#'     "diet 2 - diet 3" = c("mu:Diet2" = 1, "mu:Diet3" = -1),
#'     "diet 3 - diet 4" = c("mu:Diet3" = 1, "mu:Diet4" = -1)
#'   )
#' )
#' }
#' @export
linear_combination <- function(object, combinations, level = 0.95, covariance = full_covariance()) {
  exact_arguments("linear_combination")
  where <- "`linear_combination()`"
  check_required(missing(object), "object", where)
  check_required(missing(combinations), "combinations", where)
  check_object(object, fit_class, "object", where, "laplace()")
  check_number(level, "level", where, lower = 0, upper = 1, closed = FALSE)
  check_object(covariance, covariance_class, "covariance", where, "conditional_covariance()")
  check_converged(object, where)
  b <- coef(object, all = TRUE)
  weights <- combination_weights(combinations, b, where)
  used <- colnames(weights)[colSums(weights != 0) > 0]
  rows <- coefficient_rows(object)
  rows <- rows[match(used, rows$name), ]
  state <- rows$state
  if (any(state == "left_out")) {
    stop_laplace(
      "not_applicable", paste0("`", used[state == "left_out"][1L], "` has no estimate: its column follows from the columns before it."),
      where = where, argument = "combinations"
    )
  }
  # the library has the covariance of the numbers on the criterion only, those of the equations of hyperparameters among them
  of_hyper <- rows$of_hyper & state != "held"
  integrated <- used[state != "held" & rows$role != "on_criterion"]
  if (any(of_hyper) && length(integrated) > 0L) {
    stop_laplace(
      "not_available", paste0(
        "`linear_combination()` cannot read `", used[of_hyper][1L], "`, a coefficient of the equation of a hyperparameter, together with `", integrated[1L], "`."
      ), "Ask for them in two calls.", where, "combinations"
    )
  }
  outside <- used[state != "held" & rows$role == "on_criterion"]
  if (covariance@name == "conditional_covariance" && length(outside) > 0L) {
    stop_laplace(
      "not_applicable", paste0("`conditional_covariance()` has no variance of `", outside[1L], "`, which is estimated with the hyperparameters."),
      "Use `full_covariance()`.", where, "covariance"
    )
  }
  weights <- weights[, used, drop = FALSE]
  estimate <- drop(weights %*% b[used])
  # a value that is held has no variance
  v <- combination_covariance(object, weights[, state != "held", drop = FALSE], covariance, where)
  se <- sqrt(pmax(diag(v), 0))
  z <- stats::qnorm((1 + level) / 2)
  tested <- !is.na(se) & se > 0
  wald <- ifelse(tested, estimate / se, NA_real_)
  table <- data.frame(
    estimate = estimate, se = se, wald = wald, p = 2 * stats::pnorm(-abs(wald)), lower = estimate - z * se, upper = estimate + z * se,
    row.names = rownames(weights)
  )
  linear_combination_class(table = table, joint = joint_test(estimate, v))
}

# The covariance matrix of the combinations, from the library: NA for one that is not finite or reads a coefficient without a
# standard error.
combination_covariance <- function(f, weights, covariance, where) {
  v <- matrix(0, nrow(weights), nrow(weights), dimnames = list(rownames(weights), rownames(weights)))
  sums <- which(rowSums(weights != 0) > 0)
  if (length(sums) == 0L) return(v)
  known <- ask_fit(f, "coefficients")$coefficients
  known <- known[match(colnames(weights), coefficient_paths(known, f@names)), ]
  if (anyNA(known$term)) {
    v[sums, sums] <- combinations_on_criterion(f, weights[sums, , drop = FALSE], where)
    return(v)
  }
  asked <- lapply(unname(sums), function(i) {
    lapply(unname(which(weights[i, ] != 0)), function(j) {
      list(equation = known$equation[j], term = known$term[j], name = known$label[j], weight = weights[[i, j]])
    })
  })
  # with break-points of each subject the library has one covariance, which it gives when none is named
  kind <- if (covariance@name == "conditional_covariance") {
    "conditional"
  } else if (!fit_traits(f@data$model)$break_points) {
    "with_criterion_uncertainty"
  }
  values <- as.matrix(ask_fit(f, "linear_combinations", combinations = asked, covariance = kind, where = where)$values)
  values[is.nan(values)] <- NA_real_
  v[sums, sums] <- values
  v
}

# The same from the covariance of the numbers on the criterion, where the coefficients of the equations of hyperparameters are.
combinations_on_criterion <- function(f, weights, where) {
  t <- ask_fit(f, "criterion_covariance", where = where)
  hyper <- nzchar(t$names$of_term)
  path <- rep(NA_character_, nrow(t$names))
  of <- t$names
  of$part <- of$state <- ""
  of$name <- sub(": .*$", "", of$name)
  path[hyper] <- hyperparameter_paths(of[hyper, ], f@names)$path
  known <- ask_fit(f, "coefficients")$coefficients
  key <- function(equation, term, label) paste(equation, term, label, sep = "\r")
  at <- match(key(t$names$equation, t$names$term, t$names$name), key(known$equation, known$term, known$label))
  path[!is.na(at)] <- coefficient_paths(known[at[!is.na(at)], ], f@names)
  values <- as.matrix(t$values)[match(colnames(weights), path), match(colnames(weights), path), drop = FALSE]
  # a combination that reads a number without a variance has none
  lost <- is.na(diag(values))
  values[is.na(values)] <- 0
  out <- weights %*% values %*% t(weights)
  none <- rowSums(weights[, lost, drop = FALSE] != 0) > 0
  out[none, ] <- out[, none] <- NA_real_
  out
}

# The matrix of the weights, a row for each combination and a column for each coefficient.
combination_weights <- function(combinations, b, where) {
  if (is.numeric(combinations)) combinations <- list(combinations)
  good <- function(w) is.numeric(w) && length(w) > 0L && all(is.finite(w)) && !is.null(names(w)) && all(nzchar(names(w)))
  if (!is.list(combinations) || length(combinations) == 0L || !all(vapply(combinations, good, TRUE))) {
    stop_laplace(
      "invalid_value", "`combinations` must be a list of numeric vectors with the names of coefficients.",
      "For example `list(\"B - C\" = c(\"mu:regionB\" = 1, \"mu:regionC\" = -1))`.", where, "combinations"
    )
  }
  out <- matrix(0, length(combinations), length(b), dimnames = list(NULL, names(b)))
  for (i in seq_along(combinations)) {
    w <- combinations[[i]]
    at <- match(without_spaces(names(w)), without_spaces(names(b)))
    if (anyNA(at)) {
      near <- did_you_mean(names(w)[is.na(at)][1L], names(b))
      stop_laplace(
        "unknown_name", paste0("the fit has no coefficient `", names(w)[is.na(at)][1L], "`."),
        if (is.null(near)) "`coef(object = f, all = TRUE)` shows the names." else paste0("Did you mean `", near, "`?"), where, "combinations"
      )
    }
    if (anyDuplicated(at)) {
      stop_laplace("invalid_value", paste0("`", names(b)[at[anyDuplicated(at)]], "` is written twice in one combination."), where = where, argument = "combinations")
    }
    if (all(w == 0)) stop_laplace("invalid_value", "a combination has only zeros.", where = where, argument = "combinations")
    out[i, at] <- w
  }
  labels <- if (is.null(names(combinations))) rep("", length(combinations)) else names(combinations)
  own <- vapply(combinations, function(w) paste0(format_weight(w), names(w), collapse = " "), "")
  rownames(out) <- make.unique(unname(ifelse(nzchar(labels), labels, sub("^\\+ ", "", own))))
  out
}

format_weight <- function(w) {
  paste0(ifelse(w < 0, "- ", "+ "), ifelse(abs(w) == 1, "", paste0(vapply(abs(w), format, "", digits = 4L), " * ")))
}

# Wald's test that all the combinations are 0. Those that follow from the others are left out of it, and not counted.
joint_test <- function(estimate, v) {
  scale <- sqrt(diag(v))
  if (anyNA(v) || any(scale <= 0)) return(data.frame(wald = NA_real_, df = NA_integer_, p = NA_real_))
  decomposition <- qr(v / outer(scale, scale), tol = 1e-8)
  use <- decomposition$pivot[seq_len(decomposition$rank)]
  wald <- sum(estimate[use] * solve(v[use, use, drop = FALSE], estimate[use], tol = 0))
  data.frame(wald = wald, df = length(use), p = stats::pchisq(wald, df = length(use), lower.tail = FALSE))
}

S7::method(print, linear_combination_class) <- function(x, ...) {
  p <- function(p) format.pval(p, digits = 2L, eps = 1e-16)
  shown <- x@table
  shown$p <- ifelse(is.na(shown$p), "", p(shown$p))
  numbers <- vapply(shown, is.numeric, TRUE)
  shown[numbers] <- lapply(shown[numbers], decimals, 4L)
  print(shown)
  if (nrow(shown) > 1L && !is.na(x@joint$wald)) {
    cat("\nall equal to 0: wald ", format(x@joint$wald, digits = 4L), ", df ", x@joint$df, ", p ", p(x@joint$p), "\n", sep = "")
  }
  invisible(x)
}
