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
#' The position of a \code{\link{jump}} has no standard error: when it is the only break-point of the model and is common to
#' all rows, its interval is the likelihood ratio interval of \code{\link{confint.laplace_fit}}, from the lowest end to the
#' highest when the accepted positions form more than one interval (printed as `in 2 pieces`).
#' With more break-points, or with a \code{\link{jseg}}, `lower` and `upper` are `NA`, and \code{\link{confint.laplace_fit}}
#' gives the intervals.
#' A parameter of a nonlinear curve (\code{\link{nl}}) without explanatory variables or random effects is printed on its
#' natural scale: \eqn{\hat{\theta} = g^{-1}(\hat{\eta})}, where \eqn{g} is its link and \eqn{\hat{\eta}} the estimate that
#' \code{\link{coef.laplace_fit}} gives, with standard error \eqn{|(g^{-1})'(\hat{\eta})|\, \mathrm{se}(\hat{\eta})}, the
#' interval of \eqn{\eta} transformed by \eqn{g^{-1}}, and no test when \eqn{g} is not the identity.
#' So is a coefficient `xi[j]` of the past levels of a \code{\link{gas}}: with one lag \eqn{g} is the hyperbolic arctangent;
#' with more lags the coefficients are functions of all the partial autocorrelations, and the interval is
#' \eqn{\hat{\xi}_j \pm z_{(1 + \mathrm{level})/2}\, \mathrm{se}(\hat{\xi}_j)}.
#' The slot `@coefficients` has these numbers on the scale of the link.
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
#' The lines above the tables show the column of `weights`, the arguments of the criteria, `level` and `covariance` when they
#' differ from the defaults.
#' Printed output leaves out the standard error and the interval of a smoothing parameter `lambda` whose upper end is more than
#' \eqn{10^{10}} times the lower one; \code{\link[=confint.laplace_fit]{confint}} has them.
#' Of a penalized term, printed output shows the coefficients that a sparse penalty does not set to 0, at most 20, and how
#' many it sets to 0; \code{\link{coef.laplace_fit}} has them all.
#' Constant transitions and estimated initial states of a \code{\link{hidden_markov_distrib}}, constant weights of a
#' \code{\link{mixture_distrib}}, and the constant `mass` of an \code{\link{inflated_distrib}} or
#' \code{\link{adjusted_distrib}}, are printed as probabilities \eqn{\hat{p}}, with the standard error of the delta method
#' and the Wald interval of \eqn{\operatorname{logit}(p)} transformed back; `transition[j, k]` is the probability of going from
#' state \eqn{j} to state \eqn{k}. The slot `@coefficients` has the logits or log ratios that are estimated, and so has the printed
#' output when they have explanatory variables or random effects.
#' For an \code{\link{ordinal_distrib}}, `k = Low` in printed output is the coefficient of the comparison `mu[k]` whose `k` is the
#' category `Low`; the slot `@coefficients` and \code{\link{coef.laplace_fit}} call it `mu[1]`.
#'
#' For a vector response whose matrix is the same at every row, printed output shows the standard deviation of each response
#' (`scale` when the distrib is not Gaussian) and the correlation of each pair, with standard errors and intervals, whatever
#' the structure; so it does for the random effects of a term or of a block, where the standard deviations are below their
#' terms and the block has the correlations. For a free covariance matrix the slots
#' `@coefficients` and `@hyperparameters` keep the parameters of the model, `covariance[a]` and `covariance[a, b]`.
#'
#' `print()` of a fitted model shows the same quantities without standard errors, tests and intervals.
#'
#' The degrees of freedom `nu` and the shape `beta` of a vector response are printed on their natural scale when they are the
#' same at every row, with the standard error of the delta method and the interval of the link transformed back.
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
#'   sparse penalty), `"boundary"`, `"left_out"`, `"to_plus_infinity"`, or `"to_minus_infinity"`; for hyperparameters, it is
#'   `"estimated"`, `"held"`, `"chosen"`, or `"boundary"`.
#'   With `"to_plus_infinity"` or `"to_minus_infinity"` the likelihood keeps growing as the coefficient goes to infinity, as
#'   for the level of a factor with only zero counts. The estimate is the number where the search stopped, and `se`, `wald`,
#'   `p`, `lower`, and `upper` are `NA`.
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
  if (ended@state != "not_converged") values$matrix <- constant_tables(object, level, covariance)
  values$zeros <- zero_loadings(object@data$model)
  values$coefficients <- with_tests(values$coefficients, object, level)
  if (ended@state != "not_converged") values$coefficients <- with_jump_interval(values$coefficients, object, level)
  values$natural <- natural_numbers(object@data$model, values$coefficients, function(names) {
    covariance_if_any(object, covariance, names)
  })
  values$hyper <- hyper_with_ends(values$hyper, object, level, ended@state)
  columns <- c("name", "estimate", "se", "wald", "p", "lower", "upper", "state")
  hyper <- values$hyper[columns]
  values$hyper <- without_vague_intervals(with_sd_and_cor(values$hyper, object, level))
  written <- values$coefficients[!is_smooth_or_effect(values$coefficients, object), columns]
  rownames(written) <- NULL
  summary_class(
    coefficients = written, hyperparameters = hyper, level = level,
    lines = c(
      fit_head(object, ended), intervals_line(level, covariance), fit_blocks(object, values, function(rows) format_table_rows(rows, values)),
      "", "", ruled(""),
      if (ended@state != "not_converged") likelihood_lines(object),
      paste("elapsed time:", seconds_text(ended@seconds))
    )
  )
}

# The level and the covariance of the intervals, when they are not the defaults.
intervals_line <- function(level, covariance) {
  asked <- c(if (level != 0.95) paste("level =", format(level)), if (covariance@name != "full_covariance") call_text(covariance))
  if (length(asked) > 0L) paste("intervals:", paste(asked, collapse = ", "))
}

# The log-likelihood, marginal and conditional when the model has both.
likelihood_lines <- function(f) {
  each <- lapply(c(TRUE, FALSE), likelihood_row, f = f, corrected = FALSE, where = "`summary()`")
  said <- vapply(each, function(r) paste0(format(r$log_likelihood, digits = 7L), " (df = ", format(r$df, digits = 4L), ")"), "")
  if (each[[1L]]$only_one) return(paste("log-likelihood:", said[1L]))
  use <- !vapply(each, function(r) is.na(r$log_likelihood), TRUE)
  c("log-likelihood", paste0("  ", format(paste0(vapply(each, function(r) r$likelihood, ""), ":")), " ", said)[use])
}

# What print() and summary() write on its natural scale in place of the equations, when it is the same at every row. With
# `level` NULL, as in print(), the estimates alone.
constant_tables <- function(f, level = NULL, covariance = NULL) {
  c(matrix_tables(f, level, covariance), probability_tables(f, level, covariance), list(mass_table(f, level, covariance)))
}

# The probabilities of the hidden states of a chain or of the components of a mixture, in place of the blocks of their log
# ratios, when they are the same at every row and none is held. The interval is that of the logit.
probability_tables <- function(f, level, covariance) {
  m <- f@data$model
  if (!(m@distrib@name %in% c("mixture", "hidden_markov"))) return(NULL)
  t <- ask_fit(f, "constant_parameters", covariance = if (!is.null(covariance) && covariance@name == "conditional_covariance") "conditional")$constant_parameters
  table_of <- function(kind, in_library, title, name) {
    use <- names(m@parameters)[without_index(names(m@parameters)) == kind]
    at <- startsWith(t$parameter, paste0(in_library, "["))
    if (!any(at) || any(vapply(m@parameters[use], function(p) !is.null(p$held), TRUE))) return(NULL)
    p <- t$estimate[at]
    se <- t$standard_error[at]
    half <- normal_quantile(level) * se / (p * (1 - p))
    cells <- list(estimate = p, se = se, lower = stats::plogis(stats::qlogis(p) - half), upper = stats::plogis(stats::qlogis(p) + half))
    list(parameters = if (length(use) > 0L) use else kind, blocks = list(pair_table(title, sub(in_library, name, t$parameter[at], fixed = TRUE), cells)))
  }
  if (m@distrib@name == "mixture") return(list(table_of("weight", "component_weight", "weights of the components", "weight")))
  list(
    if (!has_varying_transitions(f)) table_of("transition", "transition", "transition probabilities", "transition"),
    if (m@distrib@values$init@name == "estimated_init") table_of("init", "initial_state", "initial probabilities", "init")
  )
}

# Whether a parameter is one estimated number, the same at every row and in no other equation.
is_free_constant <- function(f, parameter, equation, path) {
  is.null(parameter$held) && length(equation@same_as) == 0L && length(equation@terms) == 0L && length(equation@equal) == 0L &&
    identical(unlist(f@data$linear[[path]]$names, use.names = FALSE), "(Intercept)")
}

# The probabilities of the points of inflated_distrib() and adjusted_distrib(), when they are the same at every row.
mass_table <- function(f, level, covariance) {
  m <- f@data$model
  use <- names(m@parameters)[without_index(names(m@parameters)) == "mass"]
  if (length(use) == 0L || !all(vapply(use, function(p) is_free_constant(f, m@parameters[[p]], m@equations[[p]], p), TRUE))) return(NULL)
  added <- grepl("added", m@parameters[[use[1L]]]$meaning, fixed = TRUE)
  title <- if (length(use) > 1L) c("probabilities of the points", "added probabilities") else c("probability of the point", "added probability")
  block <- constant_block(f, parameter_values(names = "mass"), title[1L + added], use, use, level, covariance)
  if (length(use) > 1L && m@distrib@name %in% c("inflated", "adjusted")) block <- with_inner_part(f, block, use, level, covariance)
  list(parameters = use, blocks = list(block))
}

# With several points, a row for the probability p_0 = 1 - sum(p_j) left to the inner distrib. The equations are
# u_j = log(p_j / p_0), so d p_0 / d u_j = -p_0 p_j; the interval is that of the logit, as for the p_j.
with_inner_part <- function(f, block, use, level, covariance) {
  p <- block$cells$estimate
  rest <- 1 - sum(p)
  added <- list(estimate = rest)
  if (!is.null(level)) {
    v <- covariance_if_any(f, covariance, paste0(use, ":(Intercept)"))
    se <- rest * sqrt(sum(p * (v %*% p)))
    half <- normal_quantile(level) * se / (rest * (1 - rest))
    added <- c(added, se = se, lower = stats::plogis(stats::qlogis(rest) - half), upper = stats::plogis(stats::qlogis(rest) + half))
  }
  cells <- Map(c, block$cells, added[names(block$cells)])
  pair_table(block$title, c(block$pairs, paste(f@data$model@distrib@values$distrib@name, "part")), cells)
}

# The tables of the matrix of the responses: one element for each kind of its numbers (`sd`, `cor`, ...), with `blocks` in
# place of the equations of its `parameters`. A kind with a number that depends on explanatory variables has no table.
matrix_tables <- function(f, level, covariance) {
  m <- f@data$model
  d <- m@distrib
  if (S7::S7_inherits(d, copula_class)) {
    prefix <- "copula:"
    table <- m@copula_parameters
    equations <- m@copula_equations
    struct <- d@values$correlation
  } else if (is_vector_distrib(d)) {
    prefix <- ""
    table <- m@parameters
    equations <- m@equations
    struct <- d@matrix[[1L]]
  } else {
    return(NULL)
  }
  columns <- response_columns(m@response)
  constant <- function(p) is_free_constant(f, table[[p]], equations[[p]], paste0(prefix, p))
  kinds <- intersect(
    without_index(names(table)), c("sd", "cor", "precision_correlation", "covariance", "precision", "loading", "residual_sd", "scale", "residual_scale", "nu", "beta")
  )
  # outside the Gaussian these are not standard deviations
  size <- if (d@name %in% c("mvstudent_t1", "mvstudent_t2", "mvpowerexp1", "mvpowerexp2")) "scale" else "sd"
  shape_link <- function(kind) if (S7::S7_inherits(d, copula_class)) d@values$link_nu else d@links[[kind]]
  lapply(kinds, function(kind) {
    use <- names(table)[without_index(names(table)) == kind]
    if (!all(vapply(use, constant, TRUE))) return(NULL)
    if (kind %in% c("nu", "beta")) {
      return(list(parameters = paste0(prefix, use), blocks = list(shape_block(f, paste0(prefix, use), kind, shape_link(kind), level, covariance))))
    }
    correlations <- if (kind %in% c("cor", "precision_correlation", "covariance")) {
      list(correlation_block(f, struct, columns, level, covariance))
    }
    others <- if (kind == "covariance") {
      list(sd_block(f, columns, level, covariance, size))
    } else if (kind == "precision") {
      precision_blocks(f, use, on_cholesky_scale(table[[use[1L]]]), columns, level, covariance, size)
    } else if (is.null(correlations)) {
      block <- constant_block(f, parameter_values(names = kind), kind, use, use, level, covariance)
      list(if (kind == "loading") with_zero_loadings(block, use, zero_loadings(m)) else block)
    }
    list(parameters = paste0(prefix, use), blocks = c(others, correlations))
  })
}

# The data say nothing of a `lambda` whose interval has ends more than 1e10 times apart, as when a curve is nearly a line:
# the print has its estimate alone.
without_vague_intervals <- function(rows) {
  vague <- which(grepl(":lambda(\\[.*\\])?$", rows$name) & rows$upper > 1e10 * rows$lower)
  rows[vague, c("se", "lower", "upper")] <- NA_real_
  rows
}

normal_quantile <- function(level) if (is.null(level)) NA_real_ else stats::qnorm((1 + level) / 2)

# The covariance of the coefficients `names`: NA where the fit has none, since summary() still prints the estimates.
covariance_if_any <- function(f, covariance, names) {
  if (is.null(covariance)) return(matrix(NA_real_, length(names), length(names)))
  tryCatch(
    as.matrix(vcov(f, covariance = covariance))[names, names, drop = FALSE],
    laplace_error_not_applicable = function(e) matrix(NA_real_, length(names), length(names))
  )
}

# The degrees of freedom or the shape of several responses, the same at every row: `parameter` is estimated on the scale of
# `link`, and the interval is the one of that scale.
shape_block <- function(f, parameter, label, link, level, covariance) {
  name <- paste0(parameter, ":(Intercept)")
  eta <- coef(f)[[name]]
  se <- sqrt(as.numeric(covariance_if_any(f, covariance, name)))
  back <- function(x) link_inverse(link, x)
  step <- 1e-5 * max(1, abs(eta))
  ends <- back(eta + c(-1, 1) * normal_quantile(level) * se)
  pair_table(label, label, list(
    estimate = back(eta), se = se * abs(back(eta + step) - back(eta - step)) / (2 * step), lower = min(ends), upper = max(ends)
  ))
}

# The loadings that are 0 by construction, which the model does not have among its parameters: those of the first response
# on the factors after the first, those of the second on the factors after the second. By the parameter they follow.
zero_loadings <- function(m) {
  if (!is_vector_distrib(m@distrib) || m@distrib@matrix[[1L]]@name != "factor_matrix") return(NULL)
  q <- m@distrib@matrix[[1L]]@values$factors
  if (q == 1L) return(NULL)
  of <- function(i, j) paste0("loading[", response_columns(m@response)[i], ", factor ", j, "]")
  first <- seq_len(q - 1L)
  stats::setNames(lapply(first, function(i) of(i, seq(i + 1L, q))), of(first, first))
}

with_zero_loadings <- function(block, names, zeros) {
  from <- unlist(lapply(seq_along(names), function(k) c(k, rep(NA, length(zeros[[names[k]]])))))
  pairs <- block$pairs[from]
  pairs[is.na(from)] <- unlist(zeros[names])
  list(title = block$title, pairs = pairs, cells = lapply(block$cells, `[`, from), fixed = is.na(from))
}

# One row of new data for a fit without its rows, where any values will do.
one_row <- function(variables) {
  lapply(variables, function(v) {
    if (startsWith(v$kind, "a matrix")) {
      matrix(0, nrow = 1L, ncol = as.integer(gsub("[^0-9]", "", v$kind)), dimnames = list(NULL, v$names[[1L]]))
    } else if (!is.null(v$levels)) {
      factor(v$levels[1L], levels = v$levels)
    } else if (is.null(v$values)) {
      TRUE
    } else {
      v$values[1L]
    }
  })
}

predict_one_row <- function(f, what, level, covariance) {
  row <- if (isTRUE(f@data$without_rows)) one_row(f@data$learned$variables)
  interval <- if (!is.null(level)) confidence_interval(level = level, covariance = covariance)
  suppressWarnings(predict(f, newdata = row, what = what, interval = interval))[1L, , drop = FALSE]
}

# The table of quantities of the response that are the same at every row, `names` being their names in predict().
constant_block <- function(f, what, title, names, labels, level, covariance) {
  t <- predict_one_row(f, what, level, covariance)
  ends <- c(estimate = "", if (!is.null(level)) c(se = ".se", lower = ".lower", upper = ".upper"))
  pair_table(title, labels, lapply(ends, function(end) unlist(t[paste0(names, end)])))
}

# A line for each different correlation of a structure.
correlation_block <- function(f, struct, columns, level, covariance) {
  if (struct@name == "common_scale_matrix") struct <- struct@values$correlation
  pairs <- column_pairs(columns)
  labels <- pair_names(columns)
  use <- seq_along(pairs)
  if (length(columns) > 2L && struct@name %in% c("ar1_matrix", "compound_symmetry_matrix")) {
    use <- 1L
    labels <- "cor"
  } else if (length(columns) > 2L && struct@name == "toeplitz_matrix") {
    use <- which(vapply(pairs, function(p) p[1L] == 1L, TRUE))
    labels[use] <- paste0("cor[lag ", seq_along(use), "]")
  } else if (struct@name == "graph_matrix" && !struct@values$zeros_in_inverse) {
    use <- joined_pairs(struct, columns)
  }
  constant_block(f, correlation_values(), "cor", pair_names(columns)[use], labels[use], level, covariance)
}

# What a precision matrix Q = L L' says of each response given all the others: the standard deviation Q_jj^(-1/2) and the
# partial correlation -Q_jk (Q_jj Q_kk)^(-1/2). The library estimates L, or the diagonal of a diagonal L (`full` FALSE),
# with the logarithm on its diagonal. The standard errors are those of the delta method, and the intervals those of the
# logarithm and of the hyperbolic arctangent.
precision_blocks <- function(f, parameters, full, columns, level, covariance, size) {
  names <- paste0(parameters, ":(Intercept)")
  v <- covariance_if_any(f, covariance, names)
  d <- length(columns)
  at <- if (full) cbind(rep(seq_len(d), seq_len(d)), sequence(seq_len(d))) else cbind(seq_len(d), seq_len(d))
  on <- at[, 1L] == at[, 2L]
  l <- matrix(0, d, d)
  l[at] <- ifelse(on, exp(coef(f)[names]), coef(f)[names])
  norm <- sqrt(rowSums(l^2))
  u <- l / norm
  # the standard error of a function whose derivatives in the entries of L are `slope`
  error <- function(slope) {
    g <- slope[at] * ifelse(on, l[at], 1)
    sqrt(sum(g * (v %*% g)))
  }
  z <- normal_quantile(level)
  sd <- 1 / norm
  se <- vapply(seq_len(d), function(j) error((row(l) == j) * u / norm[j]), 0)  # of the logarithm
  sds <- list(estimate = sd, se = sd * se, lower = sd * exp(-z * se), upper = sd * exp(z * se))
  if (!full) return(list(pair_table(size, paste0(size, "[", columns, "]"), sds)))
  pairs <- utils::combn(d, 2L)
  pairs <- pairs[, order(pairs[2L, ], pairs[1L, ]), drop = FALSE]
  r <- apply(pairs, 2L, function(p) sum(u[p[1L], ] * u[p[2L], ]))
  se <- vapply(seq_along(r), function(k) {
    p <- pairs[, k]
    slope <- matrix(0, d, d)
    slope[p, ] <- (u[rev(p), ] - r[k] * u[p, ]) / norm[p]
    error(slope)
  }, 0)
  half <- z * se / (1 - r^2)
  list(
    pair_table(paste(size, "given the others"), paste0(size, "[", columns, " | others]"), sds),
    pair_table("cor given the others", sub("]$", " | others]", pair_names(columns)), list(
      estimate = -r, se = se, lower = tanh(atanh(-r) - half), upper = tanh(atanh(-r) + half)
    ))
  )
}

# The standard deviations of the responses from a free covariance matrix, with the intervals of their logarithms.
sd_block <- function(f, columns, level, covariance, size) {
  t <- predict_one_row(f, parameter_values(names = "covariance"), level, covariance)
  of <- function(end) unlist(t[paste0("covariance[", columns, "]", end)])
  sd <- sqrt(of(""))
  cells <- c(list(estimate = sd), if (!is.null(level)) list(se = of(".se") / (2 * sd), lower = sqrt(of(".lower")), upper = sqrt(of(".upper"))))
  pair_table(size, paste0(size, "[", columns, "]"), cells)
}

# A title and a line for each of `pairs`, with its numbers, or with a 0 where the number is `fixed`.
pair_table <- function(title, pairs, cells) {
  list(title = title, pairs = pairs, cells = cells, fixed = rep(FALSE, length(pairs)))
}

# The lines of a pair_table(): for summary() with the names of its columns, for print() with the estimates alone.
format_pair_table <- function(block, table) {
  names <- if (table) names(block$cells) else "estimate"
  cells <- lapply(names, function(nm) {
    x <- block$cells[[nm]]
    text <- character(length(x))
    text[!block$fixed] <- decimals(x[!block$fixed], 4L)
    text[is.na(x)] <- ""
    if (nm == "estimate") text[block$fixed] <- "0"
    format(c(if (table) nm, text), justify = "right")
  })
  lines <- do.call(paste, c(list(format(c(if (table) "", block$pairs))), cells, sep = "  "))
  fixed <- which(block$fixed) + table
  lines[fixed] <- paste(sub(" +$", "", lines[fixed]), "(fixed)", recycle0 = TRUE)
  c(block$title, sub(" +$", "", paste0("  ", lines)))
}

S7::method(print, summary_class) <- function(x, ...) {
  cat(x@lines, sep = "\n")
  invisible(x)
}

# The effective degrees of freedom of each term that has a penalty, by its path, and of each block, by its name.
effective_degrees <- function(f) {
  # the library has none for a model with break-points, and says so
  asked <- tryCatch(ask_fit(f, "degrees_of_freedom"), laplace_error_not_applicable = function(e) NULL)
  if (is.null(asked)) {
    return(numeric(0))
  }
  t <- asked$degrees_of_freedom
  path <- f@names$terms[term_key(t$equation, t$term)]
  of_block <- is.na(path) & !nzchar(t$equation) & t$term %in% names(f@data$model@blocks)
  path[of_block] <- t$term[of_block]
  use <- !is.na(path) & !is.na(t$degrees_of_freedom)
  c(stats::setNames(t$degrees_of_freedom[use], path[use]), effect_degrees(f, asked$by_column))
}

# The effective degrees of freedom of each column of the random effects, by its path, and of each level of a smooth with a
# factor in `by`, by the path of the smooth and the level. A library that does not give them has no rows for the levels.
effect_degrees <- function(f, t) {
  owner <- ifelse(nzchar(t$equation), f@names$terms[term_key(t$equation, t$term)], t$term)
  path <- vapply(seq_along(owner), function(i) {
    if (!nzchar(t$grouping[i])) return(if (is.na(owner[i])) NA_character_ else paste0(owner[i], ":", t$column[i]))
    e <- f@names$effects[[owner[i]]]
    c(e$paths[match(t$column[i], e$coordinates)], NA_character_)[1L]
  }, "")
  use <- !is.na(path) & !is.na(t$degrees_of_freedom)
  stats::setNames(t$degrees_of_freedom[use], path[use])
}

hyper_with_ends <- function(hyper, f, level, ended) {
  hyper <- with_intervals(hyper, level)
  # a number that the library estimates on another scale, such as the degrees of freedom of a Student t
  if (ended != "not_converged" && any(is.finite(hyper$se) & is.na(hyper$lower))) {
    ends <- confint(f, parm = hyper$name[hyper$state == "estimated"], level = level)
    at <- match(ends$parameter, hyper$name)
    hyper[at, c("lower", "upper")] <- ends[c("lower", "upper")]
  }
  hyper
}

# The entries of the free covariance matrix of random effects as the square roots of its diagonal, `sd`, and `cor`: rows
# added below those of the table, for the print alone. With `level`, `rows` have their intervals. Also the correlations of
# all the pairs of effects of a graph with zeros in the inverse.
with_sd_and_cor <- function(rows, f, level = NULL) {
  rows <- with_pairs_of_inverse(rows, f, level)
  entry <- grepl(":covariance[", rows$name, fixed = TRUE) & !endsWith(rows$name, " (Cholesky scale)")
  if (!any(entry)) return(rows)
  owner <- sub(":covariance\\[.*$", "", rows$name)
  t <- ask_fit(f, "correlations")$correlations
  of <- ifelse(nzchar(t$equation), f@names$terms[term_key(t$equation, t$term)], t$term)
  out <- rows
  for (o in unique(owner[entry])) {
    own <- rows[entry & owner == o, ]
    k <- seq_len(nrow(own))
    diagonal <- k %in% cumsum(k)
    sd <- own[diagonal, ]
    sd$name <- sub(":covariance[", ":sd[", sd$name, fixed = TRUE)
    sd$estimate <- sqrt(sd$estimate)
    sd$se <- sd$se / (2 * sd$estimate)
    if (!is.null(level)) sd[c("lower", "upper")] <- sqrt(sd[c("lower", "upper")])
    cor <- own[!diagonal, ]
    r <- t[of == o, ]
    cor$name <- sub(":covariance[", ":cor[", cor$name, fixed = TRUE)
    cor$estimate <- r$estimate
    cor$se <- r$standard_error
    cor$free_estimate <- atanh(r$estimate)
    cor$free_se <- r$standard_error / (1 - r$estimate^2)
    cor$state <- r$state
    out <- rbind(out, sd, if (is.null(level)) cor else with_intervals(cor, level))
  }
  out
}

with_pairs_of_inverse <- function(rows, f, level) {
  inverse <- grepl(":precision_correlation[", rows$name, fixed = TRUE) & endsWith(rows$name, " (Cholesky scale)")
  if (!any(inverse)) return(rows)
  t <- ask_fit(f, "correlations")$correlations
  of <- ifelse(nzchar(t$equation), f@names$terms[term_key(t$equation, t$term)], t$term)
  owner <- sub(":precision_correlation\\[.*$", "", rows$name)
  for (o in unique(owner[inverse])) {
    r <- t[of == o, ]
    # with an equation on one of them the correlations are not the same at every level
    if (nrow(r) == 0L) next
    pairs <- effect_pairs(o, f@names)
    cor <- rows[rep(which(inverse & owner == o)[1L], nrow(r)), ]
    path <- pairs$path[match(paste0("correlation(", r$first, ", ", r$second, ")"), pairs$library)]
    cor$name <- path
    cor$estimate <- r$estimate
    cor$se <- r$standard_error
    cor$free_estimate <- atanh(r$estimate)
    cor$free_se <- r$standard_error / (1 - r$estimate^2)
    cor$state <- r$state
    rows <- rbind(rows, if (is.null(level)) cor else with_intervals(cor, level))
  }
  rows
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

# The likelihood ratio interval of the position of a jump, which has no standard error, from the lowest end to the highest
# when it is made of pieces.
# ponytail: only with one break-point in the model. With two the search takes seconds, up to minutes: confint() has them.
with_jump_interval <- function(rows, f, level) {
  rows$pieces <- 1L
  position <- grepl(":psi\\[[0-9]+\\]:", rows$name)
  if (sum(position) != 1L || isTRUE(f@data$without_rows)) return(rows)
  at <- match(common_positions(f, rows$name), rows$name)
  if (length(at) != 1L || !is.na(rows$se[at])) return(rows)
  # of a slope and a jump together the distribution of the statistic is not known
  if (break_point_term(f@model, sub(":psi\\[.*$", "", rows$name[at]))$fn != "jump") return(rows)
  ends <- suppressWarnings(confint(f, parm = rows$name[at], level = level))
  rows$lower[at] <- ends$lower[1L]
  rows$upper[at] <- ends$upper[nrow(ends)]
  rows$pieces[at] <- nrow(ends)
  rows
}

# The library estimates a positive number by its logarithm and a correlation of two effects by its hyperbolic arctangent.
with_intervals <- function(rows, level) {
  z <- stats::qnorm((1 + level) / 2)
  rows$wald <- rows$p <- rows$lower <- rows$upper <- rep(NA_real_, nrow(rows))
  for (back in list(exp, tanh, identity)) {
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
      out[g] <- if (nm == "p") format.pval(x[g], digits = 2L, eps = 1e-16) else decimals(x[g], if (nm == "wald") 3L else 4L)
    }
    out <- trimws(out)
    out[is.na(x)] <- if (nm == "estimate") "NA" else ""
    format(c(nm, out), justify = "right")
  })
  # the numbers of a law of effects have no test
  if (all(rows$from[has] == "hyper")) cells <- cells[!(columns %in% c("wald", "p"))]
  table <- do.call(paste, c(cells, sep = "  "))
  text <- ifelse(is.na(rows$text), "", rows$text)
  width <- max(nchar(left[has | nzchar(text)])) + 2L
  pad <- function(x) paste0(x, strrep(" ", pmax(0L, width - nchar(x))))
  out <- ifelse(nzchar(text), paste0(pad(left), text), left)
  out[has] <- paste0(pad(left[has]), table[-1L], ifelse(nzchar(text[has]), paste0("  ", text[has]), ""))
  out <- c(out[1L], paste0(strrep(" ", width), table[1L]), out[-1L])
  sub(" +$", "", out)
}
