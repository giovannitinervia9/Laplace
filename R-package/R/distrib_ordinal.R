#' Ordinal distrib
#'
#' Builds a distrib for one ordered factor response with \eqn{K \ge 2} categories.
#' There are \eqn{K - 1} comparisons, and each comparison maps its probability to a linear predictor through `ordlink`.
#'
#' In \code{\link{laplace_model}}, the response is a single unquoted column name for an ordered factor with
#' \eqn{K \ge 2} levels ordered from lowest to highest (numeric columns are refused).
#' For each comparison \eqn{k \in \{1, \dots, K - 1\}}, the parameter `mu[k]` in \eqn{(-\infty, \infty)} equals
#' \eqn{g(q_k)}, where \eqn{g} is the probability link of `ordlink` and \eqn{q_k \in (0, 1)} is the comparison
#' probability (Agresti, 2010):
#'
#' | `ordlink` | `reverse = FALSE` | `reverse = TRUE` |
#' | --- | --- | --- |
#' | \code{\link{cumulative_ordlink}} | \eqn{P(Y \le k)} | \eqn{P(Y > k)} |
#' | \code{\link{adjacent_ordlink}} | \eqn{P(Y = k \mid Y \in \{k, k + 1\})} | \eqn{P(Y = k + 1 \mid Y \in \{k, k + 1\})} |
#' | \code{\link{continuation_ordlink}} | \eqn{P(Y = k \mid Y \ge k)} | \eqn{P(Y > k \mid Y \ge k)} |
#'
#' These comparison probabilities determine the category probabilities \eqn{P(Y = 1), \dots, P(Y = K)}.
#' For \code{\link{cumulative_ordlink}} with `reverse = FALSE`, \eqn{P(Y = 1) = q_1}, \eqn{P(Y = k) = q_k - q_{k - 1}}
#' for \eqn{1 < k < K}, and \eqn{P(Y = K) = 1 - q_{K - 1}} (McCullagh, 1980), which requires strictly increasing
#' comparison predictors \eqn{\eta_1 < \dots < \eta_{K-1}} (and strictly decreasing when `reverse = TRUE`; equal
#' predictors lie outside the domain).
#' For \code{\link{adjacent_ordlink}} with `reverse = FALSE`,
#' \eqn{P(Y = k) / P(Y = K) = \prod_{j = k}^{K - 1} q_j / (1 - q_j)} for \eqn{k < K}, with
#' \eqn{\sum_{k = 1}^K P(Y = k) = 1} (Goodman, 1979).
#' For \code{\link{continuation_ordlink}} with `reverse = FALSE`, \eqn{P(Y = k) = q_k \prod_{j = 1}^{k - 1} (1 - q_j)}
#' for \eqn{k < K} and \eqn{P(Y = K) = \prod_{j = 1}^{K - 1} (1 - q_j)} (Läärä and Matthews, 1985; Tutz, 1990).
#' When `reverse = TRUE`, \eqn{q_k} is replaced by \eqn{1 - q_k} in these formulas.
#'
#' With `reverse = FALSE`, a positive coefficient moves the probabilities toward the low categories, and with
#' `reverse = TRUE`, toward the high categories.
#' In `formula` of \code{\link{laplace_model}}, `mu ~ 1 + x` gives each comparison its own intercept, shares the
#' coefficient of `x` across comparisons when `parallel = TRUE`, and gives each comparison its own coefficient of `x`
#' when `parallel = FALSE` (or when `x` is omitted from the `parallel` formula; Peterson and Harrell, 1990);
#' `mu[2] ~ ...` replaces the equation of the second comparison alone.
#'
#' @param ordlink Ordinal link for the comparison probabilities, built by \code{\link{cumulative_ordlink}} (the default),
#'   \code{\link{adjacent_ordlink}}, or \code{\link{continuation_ordlink}}.
#' @param parallel Either `TRUE`, `FALSE`, or a one-sided formula such as `~ age` for the explanatory variables that share
#'   one coefficient across all comparisons. With `TRUE` (the default), all explanatory variables (but not the intercept)
#'   share coefficients across comparisons, which with cumulative logits gives the proportional odds model; with `FALSE`,
#'   none do; with a formula, only the named variables do. Package terms such as `s()` in `parallel`, and variables absent
#'   from the model's equations, are refused.
#' @param reverse If `FALSE` (the default), comparisons model the lower-category probabilities shown in the table above.
#'   If `TRUE`, they model the complementary upper-category probabilities.
#'
#' @return A `laplace_distrib` distrib.
#' @references
#' McCullagh, P. (1980). Regression models for ordinal data. *Journal of the Royal Statistical Society Series B:
#' Statistical Methodology*, 42(2), 109--142. \doi{10.1111/j.2517-6161.1980.tb01109.x}
#'
#' Agresti, A. (2010). Analysis of Ordinal Categorical Data. Wiley. \doi{10.1002/9780470594001}
#'
#' Goodman, L. A. (1979). Simple models for the analysis of association in cross-classifications having ordered
#' categories. *Journal of the American Statistical Association*, 74(367), 537--552.
#' \doi{10.1080/01621459.1979.10481650}
#'
#' Läärä, E. and Matthews, J. N. S. (1985). The equivalence of two models for ordinal data. *Biometrika*, 72(1),
#' 206--207. \doi{10.1093/biomet/72.1.206}
#'
#' Tutz, G. (1990). Sequential item response models with an ordered response. *British Journal of Mathematical and
#' Statistical Psychology*, 43(1), 39--55. \doi{10.1111/j.2044-8317.1990.tb00925.x}
#'
#' Peterson, B. and Harrell, F. E. (1990). Partial proportional odds models for ordinal response variables.
#' *Applied Statistics*, 39(2), 205--217. \doi{10.2307/2347760}
#' @seealso \code{\link{cumulative_ordlink}}, \code{\link{adjacent_ordlink}}, \code{\link{continuation_ordlink}},
#'   \code{\link{multinomial_distrib}}, \code{\link{laplace_model}}
#' @examples
#' ordinal_distrib()
#' ordinal_distrib(ordlink = adjacent_ordlink(link = probit_link()), parallel = ~ age)
#' @export
ordinal_distrib <- function(ordlink = cumulative_ordlink(), parallel = TRUE, reverse = FALSE) {
  exact_arguments("ordinal_distrib")
  where <- "`ordinal_distrib()`"
  check_object(ordlink, ordlink_class, "ordlink", where, "cumulative_ordlink()")
  check_parallel(parallel, where)
  reverse <- check_flag(reverse, "reverse", where)
  built_distrib("ordinal", list(ordlink = ordlink, parallel = parallel, reverse = reverse))
}

#' Cumulative ordinal link
#'
#' Builds an ordinal link that models the cumulative probabilities \eqn{P(Y \le k)} (or \eqn{P(Y > k)} when
#' `reverse = TRUE`) for ordered categories \eqn{1, \dots, K}.
#' It is passed to the `ordlink` argument of \code{\link{ordinal_distrib}}.
#'
#' With \eqn{q_k = g^{-1}(\eta_k)} for \eqn{k = 1, \dots, K - 1} and `reverse = FALSE`, category probabilities are
#' \eqn{P(Y = 1) = q_1}, \eqn{P(Y = k) = q_k - q_{k - 1}} for \eqn{1 < k < K}, and \eqn{P(Y = K) = 1 - q_{K - 1}},
#' requiring strictly increasing predictors \eqn{\eta_1 < \dots < \eta_{K-1}} (McCullagh, 1980; Agresti, 2010). When
#' `reverse = TRUE`, \eqn{q_k} is replaced by \eqn{1 - q_k} and predictors must be strictly decreasing.
#'
#' @param link Probability link built by \code{\link{logit_link}} (the default), \code{\link{probit_link}},
#'   \code{\link{cauchit_link}}, \code{\link{cloglog_link}}, or \code{\link{loglog_link}}. Other links are refused.
#'
#' @return A `laplace_ordlink` ordinal link.
#' @references
#' McCullagh, P. (1980). Regression models for ordinal data. *Journal of the Royal Statistical Society Series B:
#' Statistical Methodology*, 42(2), 109--142. \doi{10.1111/j.2517-6161.1980.tb01109.x}
#'
#' Agresti, A. (2010). Analysis of Ordinal Categorical Data. Wiley. \doi{10.1002/9780470594001}
#' @seealso \code{\link{ordinal_distrib}}, \code{\link{adjacent_ordlink}}, \code{\link{continuation_ordlink}},
#'   \code{\link{logit_link}}, \code{\link{probit_link}}
#' @examples
#' cumulative_ordlink()
#' cumulative_ordlink(link = probit_link())
#' @export
cumulative_ordlink <- function(link = logit_link()) {
  exact_arguments("cumulative_ordlink")
  make_ordlink("cumulative_ordlink", link)
}

#' Adjacent-categories ordinal link
#'
#' Builds an ordinal link that models the adjacent-category probabilities \eqn{P(Y = k \mid Y \in \{k, k + 1\})} (or
#' \eqn{P(Y = k + 1 \mid Y \in \{k, k + 1\})} when `reverse = TRUE`) for ordered categories \eqn{1, \dots, K}.
#' It is passed to the `ordlink` argument of \code{\link{ordinal_distrib}}.
#'
#' With \eqn{q_k = g^{-1}(\eta_k)} for \eqn{k = 1, \dots, K - 1} and `reverse = FALSE`, category probabilities satisfy
#' \eqn{P(Y = k) / P(Y = K) = \prod_{j = k}^{K - 1} q_j / (1 - q_j)} for \eqn{k < K}, normalized so that
#' \eqn{\sum_{k = 1}^K P(Y = k) = 1} (Goodman, 1979; Agresti, 2010). When `reverse = TRUE`, \eqn{q_k} is replaced by
#' \eqn{1 - q_k}.
#'
#' @param link Probability link built by \code{\link{logit_link}} (the default), \code{\link{probit_link}},
#'   \code{\link{cauchit_link}}, \code{\link{cloglog_link}}, or \code{\link{loglog_link}}. Other links are refused.
#'
#' @return A `laplace_ordlink` ordinal link.
#' @references
#' Agresti, A. (2010). Analysis of Ordinal Categorical Data. Wiley. \doi{10.1002/9780470594001}
#'
#' Goodman, L. A. (1979). Simple models for the analysis of association in cross-classifications having ordered
#' categories. *Journal of the American Statistical Association*, 74(367), 537--552.
#' \doi{10.1080/01621459.1979.10481650}
#' @seealso \code{\link{ordinal_distrib}}, \code{\link{cumulative_ordlink}}, \code{\link{continuation_ordlink}},
#'   \code{\link{logit_link}}, \code{\link{probit_link}}
#' @examples
#' adjacent_ordlink()
#' adjacent_ordlink(link = probit_link())
#' @export
adjacent_ordlink <- function(link = logit_link()) {
  exact_arguments("adjacent_ordlink")
  make_ordlink("adjacent_ordlink", link)
}

#' Continuation-ratio ordinal link
#'
#' Builds an ordinal link that models the continuation-ratio probabilities \eqn{P(Y = k \mid Y \ge k)} (or
#' \eqn{P(Y > k \mid Y \ge k)} when `reverse = TRUE`) for ordered categories \eqn{1, \dots, K}.
#' It is passed to the `ordlink` argument of \code{\link{ordinal_distrib}}.
#'
#' With \eqn{q_k = g^{-1}(\eta_k)} for \eqn{k = 1, \dots, K - 1} and `reverse = FALSE`, category probabilities are
#' \eqn{P(Y = k) = q_k \prod_{j = 1}^{k - 1} (1 - q_j)} for \eqn{k < K} and
#' \eqn{P(Y = K) = \prod_{j = 1}^{K - 1} (1 - q_j)} (Läärä and Matthews, 1985; Tutz, 1990; Agresti, 2010). When
#' `reverse = TRUE`, \eqn{q_k} is replaced by \eqn{1 - q_k}.
#'
#' @param link Probability link built by \code{\link{logit_link}} (the default), \code{\link{probit_link}},
#'   \code{\link{cauchit_link}}, \code{\link{cloglog_link}}, or \code{\link{loglog_link}}. Other links are refused.
#'
#' @return A `laplace_ordlink` ordinal link.
#' @references
#' Agresti, A. (2010). Analysis of Ordinal Categorical Data. Wiley. \doi{10.1002/9780470594001}
#'
#' Läärä, E. and Matthews, J. N. S. (1985). The equivalence of two models for ordinal data. *Biometrika*, 72(1),
#' 206--207. \doi{10.1093/biomet/72.1.206}
#'
#' Tutz, G. (1990). Sequential item response models with an ordered response. *British Journal of Mathematical and
#' Statistical Psychology*, 43(1), 39--55. \doi{10.1111/j.2044-8317.1990.tb00925.x}
#' @seealso \code{\link{ordinal_distrib}}, \code{\link{cumulative_ordlink}}, \code{\link{adjacent_ordlink}},
#'   \code{\link{logit_link}}, \code{\link{cloglog_link}}
#' @examples
#' continuation_ordlink()
#' continuation_ordlink(link = cloglog_link())
#' @export
continuation_ordlink <- function(link = logit_link()) {
  exact_arguments("continuation_ordlink")
  make_ordlink("continuation_ordlink", link)
}

make_ordlink <- function(name, link) {
  where <- paste0("`", name, "()`")
  check_object(link, link_class, "link", where, "logit_link()")
  allowed <- c("logit", "probit", "cauchit", "cloglog", "loglog")
  if (!(link@name %in% allowed)) {
    stop_laplace(
      code = "invalid_value",
      sentence = paste0("`link` must be the link of a probability, not the ", link_text(link), "."),
      remedy = paste0("Use one of ", quoted(paste0(allowed, "_link()")), "."),
      where = where,
      argument = "link"
    )
  }
  ordlink_class(name = name, values = list(link = link))
}

check_parallel <- function(parallel, where) {
  refuse <- function(sentence) stop_laplace("invalid_value", sentence, where = where, argument = "parallel")
  if (inherits(parallel, "formula") && length(parallel) == 2L) {
    if (contains_package_term(parallel[[2L]])) {
      refuse(paste0("`", expr_text(parallel[[2L]]), "` cannot be used in `parallel`: write variables."))
    }
    linear_columns(parallel, where)
  } else if (!is.logical(parallel) || length(parallel) != 1L || is.na(parallel)) {
    refuse("`parallel` must be TRUE, FALSE or a one-sided formula such as `~ age`.")
  }
}

parallel_columns <- function(distrib) {
  setdiff(linear_columns(distrib@values$parallel, "`ordinal_distrib()`"), "(Intercept)")
}

# The columns of the equation of `mu` that have one coefficient for each comparison.
separate_columns <- function(distrib, columns) {
  parallel <- distrib@values$parallel
  if (inherits(parallel, "formula")) {
    setdiff(columns, parallel_columns(distrib))
  } else if (parallel) {
    intersect(columns, "(Intercept)")
  } else {
    columns
  }
}

# The entry of `mu`, or of `mu[k]` for the comparison `k`.
ordinal_parameter <- function(distrib, k = NULL) {
  v <- distrib@values
  events <- switch(
    v$ordlink@name,
    cumulative_ordlink = c("P(Y <= k)", "P(Y > k)"),
    adjacent_ordlink = c("P(Y = k | Y = k or k + 1)", "P(Y = k + 1 | Y = k or k + 1)"),
    continuation_ordlink = c("P(Y = k | Y >= k)", "P(Y > k | Y >= k)")
  )
  event <- events[if (v$reverse) 2L else 1L]
  if (!is.null(k)) {
    event <- gsub("\\bk\\b", k, gsub("k + 1", k + 1, event, fixed = TRUE))
  }
  meaning <- if (!is.null(k)) {
    ""
  } else if (inherits(v$parallel, "formula")) {
    paste0("one equation for each k, ", quoted(parallel_columns(distrib)), " in common")
  } else if (v$parallel) {
    "one intercept for each k"
  } else {
    "one equation for each k"
  }
  described_parameter(
    "mu", paste0(link_text(v$ordlink@values$link), " of ", event), 0, 1,
    indices = if (is.null(k)) list() else list(as.character(k)), meaning = meaning
  )
}

# `mu[k]` exists for every comparison, whose number is known with the data: here only those written in `formula`.
add_comparisons <- function(table, distrib, formula) {
  written <- unlist(lapply(formula, function(f) {
    key <- if (inherits(f, "formula") && length(f) == 3L) parameter_key(f[[2L]])
    if (identical(key$base, "mu") && length(key$indices) == 1L && grepl("^[1-9][0-9]*$", key$indices)) key$indices
  }))
  extra <- lapply(sort(unique(as.numeric(written))), function(k) ordinal_parameter(distrib, k))
  c(table, name_entries(extra))
}

check_parallel_columns <- function(distrib, equations) {
  if (!inherits(distrib@values$parallel, "formula")) {
    return(invisible(NULL))
  }
  columns <- setdiff(unique(unlist(lapply(equations, function(eq) eq@columns))), "(Intercept)")
  for (nm in setdiff(parallel_columns(distrib), columns)) {
    unknown_name(nm, columns, "`ordinal_distrib()`, argument `parallel`", argument = "parallel")
  }
}
