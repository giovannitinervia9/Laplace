# The likelihood ratio test between fitted models.

#' Tests between fitted models and of the terms of one model
#'
#' Compares two or more nested models fitted by \code{\link{laplace}} using likelihood ratio tests.
#' Given a single model, `anova()` tests each term while keeping all other terms in the model.
#'
#' When comparing two or more models, the models are ordered by `df`, which is the number of estimated hyperparameters
#' (smoothing parameters, standard deviations of random effects, and other penalty parameters) plus the number of
#' unpenalized coefficients.
#' The unpenalized part of a smooth is counted when it is estimated together with the hyperparameters: under
#' \code{\link{ml}} for every smooth, and under \code{\link{reml}} for the smooths of the parameters other than the
#' mean.
#' Each model is tested against the preceding one.
#' For consecutive models with log-likelihoods \eqn{\ell_0} and \eqn{\ell_1} (marginal log-likelihoods when random
#' effects or smooth terms are present, or restricted marginal log-likelihoods after \code{\link{reml}}), the test
#' statistic is
#' \deqn{\Lambda = 2(\ell_1 - \ell_0).}
#'
#' For nested models adding unconstrained parameters in the interior of the parameter space, \eqn{\Lambda} is compared
#' against a chi-squared distribution (Wilks, 1938).
#' When the larger model adds one variance parameter (such as that of \code{\link{random}}), the null value `0` lies on
#' the boundary of its domain, so the reference distribution is a mixture of chi-squared distributions reported in
#' `reference` (Self and Liang, 1987; Stram and Lee, 1994).
#' Normal random effects of one grouping variable can be compared when the covariance matrix of the smaller model is a
#' special case of that of the larger one: `random(1 | g)` with `random(1 + x | g)`, or
#' `random(1 + x | g, correlated = FALSE)` with `random(1 + x | g)`. When a variance of the smaller model is estimated at `0`,
#' `p` is `NA`.
#' For other additions, such as a smooth term, the reference distribution is not known, so `p` is `NA` and a warning of
#' class `laplace_warning_no_test` is raised.
#' When models differ in the number of break-points, the position is not identified under a zero change and the usual
#' chi-squared reference distribution does not hold: use \code{\link{break_point_test}}.
#'
#' Models must all use the restricted marginal likelihood (fitted with \code{\link{reml}} when random effects or smooth
#' terms are present), or none of them may.
#' On the restricted marginal likelihood, they must also share the same unpenalized coefficients and the same
#' \code{\link{s}} and \code{\link{te}} smooths (with the same variables, `by` variable, basis, and `k`) among smooths
#' that have a `by` variable or an unpenalized null space larger than a constant (all except cyclic, Fourier, and
#' order-1 smooths).
#'
#' When testing one model, `anova()` differs from \code{\link[stats]{anova.lm}}, which adds terms sequentially and tests
#' each term against the ones before it.
#' For an unpenalized term in an equation, let \eqn{\hat{b}} be its vector of estimated coefficients, grouping all
#' coefficients of a factor together, and let \eqn{V} be their covariance matrix from \code{\link{vcov.laplace_fit}}.
#' The test statistic is \eqn{\hat{b}^\top V^{-1} \hat{b}}, which is compared with a chi-squared distribution whose
#' degrees of freedom equal the number of coefficients in \eqn{\hat{b}} (Wald, 1943).
#' Intercepts and coefficients held by `fixed` in \code{\link{laplace_model}} are not tested.
#' The terms of the equations in `subformulas`, and those of the equation of a hyperparameter, have the same test.
#' The random effects of that term have none, so their row is `NA`: compare the model with one that does not have them.
#' When a model includes an interaction, the test of a main effect depends on the contrasts of the factors and on where
#' the other interacting variable is `0`.
#'
#' @section Usage:
#' ```r
#' anova(object, ...)
#' ```
#'
#' @param object A model fitted by \code{\link{laplace}}.
#' @param ... Additional models fitted by \code{\link{laplace}} to compare with `object`. Omit `...` to test the terms of
#'   `object` alone. Models compared together must share the same response, and either all or none must use the restricted
#'   marginal likelihood.
#'
#' @return With one model, a data frame with one row per term, named like `mu:age`, and columns `statistic`, `df`, and `p`.
#'   With two or more models, a data frame with one row per model and columns `log_likelihood`, `df`, `statistic`, `p`, and
#'   `reference`, which names the reference distribution under the smaller model. The first row has `NA` for `statistic`
#'   and `p`, and `""` for `reference`.
#'   With one model, `seg()`, `jump()`, and `jseg()` have a row without a test, because their test is
#'   \code{\link{break_point_test}}.
#' @references
#' Wald, A. (1943). Tests of statistical hypotheses concerning several parameters when the number of observations is
#'   large. *Transactions of the American Mathematical Society*, 54(3), 426--482. \doi{10.1090/s0002-9947-1943-0012401-3}
#'
#' Wilks, S. S. (1938). The large-sample distribution of the likelihood ratio for testing composite hypotheses. *The
#'   Annals of Mathematical Statistics*, 9(1), 60--62. \doi{10.1214/aoms/1177732360}
#'
#' Self, S. G. and Liang, K.-Y. (1987). Asymptotic properties of maximum likelihood estimators and likelihood ratio tests
#'   under nonstandard conditions. *Journal of the American Statistical Association*, 82(398), 605--610.
#'   \doi{10.1080/01621459.1987.10478472}
#'
#' Stram, D. O. and Lee, J. W. (1994). Variance components testing in the longitudinal mixed effects model. *Biometrics*,
#'   50(4), 1171--1177. \doi{10.2307/2533455}
#' @seealso \code{\link{logLik.laplace_fit}}, \code{\link{AIC.laplace_fit}}, \code{\link{BIC.laplace_fit}},
#'   \code{\link{ml}}, \code{\link{reml}}
#' @examples
#' \dontrun{
#' m1 <- laplace_model(
#'   response = weight,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 1 + Time)
#' )
#' m2 <- update(object = m1, formula = list(mu ~ 1 + Time + random(1 | Chick)))
#' f1 <- laplace(model = m1, data = ChickWeight)
#' f2 <- laplace(model = m2, data = ChickWeight)
#' anova(object = f1, f2)
#' anova(object = f1)
#' }
#' @importFrom stats anova
#' @name anova.laplace_fit
S7::method(anova, fit_class) <- function(object, ...) {
  where <- "`anova()`"
  fits <- list(object, ...)
  names <- c(deparse1(substitute(object)), dots_text(substitute(list(...))))
  if (length(fits) == 1L) {
    return(term_tests(object, where))
  }
  check_fits(fits, names, where)
  rows <- lapply(fits, likelihood_row, marginal = TRUE, corrected = FALSE, where = where)
  check_comparable(fits, names, rows, where)
  order <- order(vapply(rows, function(r) r$df, 0))
  fits <- fits[order]
  names <- names[order]
  tests <- lapply(seq_along(fits)[-1L], function(i) {
    pair <- c(i - 1L, i)
    test <- function(p) {
      ask_fits(fits[p], "likelihood_ratio_test", where = paste0(where, " of ", paste0("`", names[pair], "`", collapse = " and ")))$likelihood_ratio_test
    }
    if (diff(vapply(rows[order][pair], function(r) r$df, 0)) > 0) return(test(pair))
    # one model written in two ways is seen as such in one of the two orders only
    tryCatch(test(pair), laplace_error = function(e) tryCatch(test(rev(pair)), laplace_error = function(other) stop(e)))
  })
  of_tests <- function(name, none) c(none, vapply(tests, function(t) t[[name]], none))
  warn_no_test(of_tests("no_p_value_because", ""), where)
  kind <- unique(unlist(lapply(rows, function(r) if (!r$only_one) r$likelihood)))
  printed_table(data.frame(
    log_likelihood = vapply(rows, function(r) r$log_likelihood, 0)[order], df = vapply(rows, function(r) r$df, 0)[order],
    statistic = of_tests("statistic", NA_real_), p = of_tests("p_value", NA_real_), reference = of_tests("reference", ""),
    row.names = make.unique(names)
  ), paste0("Likelihood ratio tests", if (length(kind) == 1L) paste0(", ", kind, " log-likelihood")))
}

warn_no_test <- function(why, where) {
  why <- unique(setdiff(why, ""))
  if (length(why) > 0L) {
    warning(warningCondition(
      paste0(where, ": `p` is missing: ", paste(plain_words(why), collapse = "; "), "."), class = c("laplace_warning_no_test", "laplace_warning"), call = NULL
    ))
  }
}

# `mu:random(1 | g):sigma:treated` for the term `linear(treated)` of the library in its equation `mu:random(1 | g).sigma`, and the
# effects themselves, a block without an equation. NA for a constant, and for a block of the user.
term_of_equation <- function(f, equation, term) {
  owner <- names(f@names$hyper_names)
  if (!nzchar(equation) && term %in% setdiff(owner, names(f@model@blocks))) return(term)
  owner <- owner[startsWith(equation, paste0(owner, "."))]
  if (length(owner) == 0L || term == "intercept") return(NA_character_)
  owner <- owner[which.max(nchar(owner))]
  row <- data.frame(equation = "", term = owner, part = "", name = substring(equation, nchar(owner) + 2L), state = "")
  path <- hyperparameter_paths(row, f@names)$path
  labels <- names(f@data$linear[[path]]$names)
  paste0(path, ":", labels[match(term, paste0("linear(", labels, ")"))])
}

# A test of each term of one model, with all the others in it: Wald's for the terms without a penalty, whose columns have
# one coefficient each in R and are one term of the library, and that of the library for the others.
term_tests <- function(f, where) {
  check_converged(f, where)
  v <- vcov(f)
  # a coefficient that is held has no variance, and is not tested
  b <- coef(f)[rownames(v)]
  # `mu[1]:x` is of the equation of `mu`
  common <- sub("^([^:[]*)\\[[^:]*\\]:", "\\1:", names(b))
  linear <- do.call(c, lapply(names(f@data$linear), function(path) {
    labels <- f@data$linear[[path]]$names
    labels <- labels[names(labels) != "(Intercept)"]
    tests <- lapply(labels, function(columns) {
      # an ordinal response has one coefficient for each comparison
      own <- paste0(path, ":", columns)
      at <- which(names(b) %in% own | common %in% own)
      if (length(at) > 0L) joint_test(b[at], v[at, at, drop = FALSE])
    })
    stats::setNames(tests, sprintf("%s:%s", path, names(labels)))
  }))
  linear <- do.call(rbind, linear[!vapply(linear, is.null, TRUE)])
  # ponytail: the libraries before the question `term_tests` do not know it; remove when the package needs one that does
  t <- if (length(f@names$terms) + length(f@names$hyper_names) > 0L) {
    tryCatch(ask_fit(f, "term_tests", where = where)$term_tests, laplace_error_invalid_text = function(e) {
      stop_laplace(
        "not_available", paste0("the test of `", c(f@names$terms, names(f@names$hyper_names))[[1L]], "` is not in this version."),
        "Give the model without the term too: `anova(smaller, larger)`.", where
      )
    })
  }
  # the terms of the library, and those of the equations of hyperparameters
  name <- unname(f@names$terms[term_key(t$equation, t$term)])
  other <- which(is.na(name))
  name[other] <- vapply(other, function(i) term_of_equation(f, t$equation[i], t$term[i]), "")
  use <- which(!is.na(name))
  # the library says also why a term of the equation of a hyperparameter has no test
  linear <- linear[!(rownames(linear) %in% name), ]
  of_library <- data.frame(
    statistic = t$statistic[use], df = t$reference_degrees_of_freedom[use], p = t$p_value[use], row.names = name[use]
  )
  warn_no_test(t$no_test_because[use], where)
  bends <- setdiff(unname(unlist(Filter(function(name) isTRUE(break_point_term(f@data$model, name)$fn %in% c("seg", "jump", "jseg")), f@names$terms))), rownames(of_library))
  out <- rbind(
    data.frame(statistic = numeric(0), df = numeric(0), p = numeric(0)),
    if (!is.null(linear)) stats::setNames(linear, c("statistic", "df", "p")), if (length(use) > 0L) of_library,
    if (length(bends) > 0L) data.frame(statistic = NA_real_, df = NA_real_, p = NA_real_, row.names = bends)
  )
  first <- function(x) sub(":.*$", "", x)
  out <- out[order(match(first(rownames(out)), unique(first(names(f@data$linear))))), ]
  notes <- ifelse(rownames(out) %in% bends, "no test: use break_point_test()", ifelse(is.na(out$p), "no test", ""))
  printed_table(out, "Tests of the terms, each with all the others in the model", stats::setNames(notes, rownames(out)))
}

# A data frame that prints as the tables of summary(), and so do some of its rows. With other columns it prints as a data frame.
printed_table <- function(table, title, notes = NULL) {
  structure(table, title = title, notes = notes, class = c("laplace_table", "data.frame"))
}

# The table of hyperparameter_values(): the numbers that are the same at every level together, then one part for each of the others.
print_values_by_name <- function(x, title) {
  cat(title, "\n", sep = "")
  numbers <- c("estimate", "se", "lower", "upper")
  at <- setdiff(names(x), c("name", numbers, "state"))
  # the lines of `rows`, whose first columns are `left`
  part <- function(rows, left, of = rep(1L, nrow(rows))) {
    cells <- lapply(numbers, function(nm) {
      out <- character(nrow(rows))
      for (g in split(seq_along(out), of)) out[g] <- decimals(rows[[nm]][g], 4L)
      format(c(nm, ifelse(is.na(rows[[nm]]), "", out)), justify = "right")
    })
    columns <- c(left, cells, list(c("", ifelse(rows$state == "estimated", "", rows$state))))
    sub(" +$", "", paste0("  ", do.call(paste, c(columns, sep = "  "))))
  }
  constant <- Reduce(`&`, lapply(x[at], is.na))
  if (any(constant)) {
    same <- x[constant, ]
    # the same decimals for all, but for a held or infinite number
    of <- ifelse(is.na(same$se), same$name, "")
    cat("", part(same, list(format(c("", same$name))), of), sep = "\n")
  }
  for (name in unique(x$name[!constant])) {
    all <- x[x$name == name, ]
    rows <- utils::head(all, 10L)
    cat("", name, part(rows, lapply(at, function(nm) format(c(nm, as.character(rows[[nm]]))))), sep = "\n")
    more <- nrow(all) - nrow(rows)
    if (more > 0L) cat("  (", more, " more ", if (identical(at, "level")) "level" else "row", if (more > 1L) "s", ")\n", sep = "")
  }
}

#' @exportS3Method base::print
print.laplace_table <- function(x, ...) {
  plain <- as.data.frame(x)
  class(plain) <- "data.frame"
  title <- attr(x, "title")
  intervals <- all(c("parameter", "estimate", "piece", "lower", "upper", "state") %in% names(x))
  if (!is.null(title) && nrow(x) > 0L && all(c("name", "estimate", "se", "lower", "upper", "state") %in% names(x))) {
    print_values_by_name(plain, title)
    return(invisible(x))
  }
  bends <- all(c("term", "npsi_null", "npsi_alternative", "psi", "statistic", "p", "test", "nsim_used") %in% names(x))
  if (is.null(title) || nrow(x) == 0L || !(intervals || bends || all(c("statistic", "df", "p") %in% names(x)))) {
    attr(plain, "title") <- attr(plain, "notes") <- NULL
    print(plain, ...)
    return(invisible(x))
  }
  number <- function(v, digits, of = seq_along(v)) {
    out <- character(length(v))
    for (g in split(seq_along(v), of)) out[g] <- decimals(v[g], digits)
    ifelse(is.na(v), "", trimws(out))
  }
  p_values <- function(p) ifelse(is.na(p), "", vapply(p, format.pval, "", digits = 2L, eps = 1e-16))
  if (intervals) {
    # the numbers of one equation, or of one term, have the same decimals
    of <- ifelse(grepl("^[^:]*:.*\\(.*\\):", x$parameter), sub(":[^:]*$", "", x$parameter), sub(":.*$", "", x$parameter))
    left <- paste0(x$parameter, ifelse(x$parameter %in% x$parameter[x$piece > 1L], paste0(", piece ", x$piece), ""))
    cells <- list(estimate = number(x$estimate, 4L, of), lower = number(x$lower, 4L, of), upper = number(x$upper, 4L, of))
    text <- list(ifelse(x$state == "found", "", x$state))
  } else if (bends) {
    each <- seq_len(nrow(x))
    left <- x$term
    cells <- list(
      `break-points` = paste(x$npsi_null, "vs", x$npsi_alternative), statistic = number(x$statistic, 4L, each), p = p_values(x$p),
      psi = number(x$psi, 4L)
    )
    # the test is in the title when it is the same for all the rows
    how <- paste0(x$test, "()", ifelse(is.na(x$nsim_used), "", paste0(", ", x$nsim_used, " samples")))
    same <- length(unique(how)) == 1L
    if (same) title <- paste0(title, ", ", how[1L])
    text <- list(if (same) rep("", nrow(x)) else how)
  } else {
    left <- rownames(x)
    each <- seq_len(nrow(x))
    cells <- list(
      `log-likelihood` = if (!is.null(x$log_likelihood)) trimws(format(x$log_likelihood, digits = 7L)), df = number(x$df, 4L, each),
      statistic = number(x$statistic, 4L, each), p = p_values(x$p)
    )
    cells <- if (is.null(x$log_likelihood)) cells[c("statistic", "df", "p")] else cells
    text <- if (is.null(x$reference)) list(unname(attr(x, "notes")[rownames(x)])) else list(reference = x$reference)
  }
  columns <- c(
    list(format(c("", left))), lapply(names(cells), function(nm) format(c(nm, trimws(cells[[nm]])), justify = "right")),
    list(c(if (is.null(names(text))) "" else names(text), text[[1L]]))
  )
  cat(title, "", sub(" +$", "", paste0("  ", do.call(paste, c(columns, sep = "  ")))), sep = "\n")
  invisible(x)
}
