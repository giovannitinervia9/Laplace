# What a fit says of the response itself: its moments and quantiles, its residuals, and responses drawn from the fit.

#' Select moments of the response for prediction
#'
#' Requests the mean, the variance, or the standard deviation of the response in `what` of
#' \code{\link{predict.laplace_fit}} and \code{\link{fitted.laplace_fit}}.
#'
#' The moments are those of the distrib of the response, with its truncation, its points of mass, and its components.
#' The mean can therefore differ from the parameter `mu`: in a zero-inflated Poisson model with probability \eqn{\pi} of
#' an extra zero, the mean is \eqn{(1 - \pi)\mu}. A moment that does not exist is `NaN`, and an infinite moment is
#' `Inf`.
#'
#' @param names A character vector containing one or more of `"mean"`, `"variance"`, and `"standard_deviation"`.
#'
#' @return A `laplace_quantity` specification.
#' @seealso \code{\link{predict.laplace_fit}}, \code{\link{fitted.laplace_fit}}, \code{\link{quantile_values}},
#'   \code{\link{parameter_values}}
#' @examples
#' moment_values(names = c("mean", "variance"))
#' @export
moment_values <- function(names = "mean") {
  exact_arguments("moment_values")
  where <- "`moment_values()`"
  known <- c("mean", "variance", "standard_deviation")
  if (!is.character(names) || length(names) == 0L || !all(names %in% known)) {
    stop_laplace(
      "invalid_value", paste0("`names` must be one or more of ", quoted(sprintf('"%s"', known)), "."), where = where, argument = "names"
    )
  }
  quantity_class(name = "moment_values", values = list(names = unique(names)))
}

#' Select quantiles of the response for prediction
#'
#' Requests quantiles of the response in `what` of \code{\link{predict.laplace_fit}} and
#' \code{\link{fitted.laplace_fit}}.
#'
#' The quantile at probability \eqn{p} is the smallest value \eqn{q} such that \eqn{P(Y \le q) \ge p}, where \eqn{Y} is the
#' response of the row. The quantiles are evaluated at the parameter estimates, so the interval between two quantiles does
#' not include the uncertainty of the estimates; \code{\link{prediction_interval}} includes it.
#'
#' @param probabilities A numeric vector of probabilities strictly between `0` and `1`.
#'
#' @return A `laplace_quantity` specification.
#' @seealso \code{\link{predict.laplace_fit}}, \code{\link{fitted.laplace_fit}}, \code{\link{moment_values}},
#'   \code{\link{parameter_values}}
#' @examples
#' quantile_values(probabilities = c(0.1, 0.9))
#' @export
quantile_values <- function(probabilities = c(0.05, 0.5, 0.95)) {
  exact_arguments("quantile_values")
  p <- probabilities
  if (!is.numeric(p) || length(p) == 0L || anyNA(p) || any(p <= 0 | p >= 1)) {
    stop_laplace(
      "invalid_value", "`probabilities` must be numbers between 0 and 1, such as `c(0.05, 0.95)`.",
      where = "`quantile_values()`", argument = "probabilities"
    )
  }
  quantity_class(name = "quantile_values", values = list(probabilities = unique(as.double(p))))
}

#' Simulate with new random effects
#'
#' Draws new random effects for the groups in each simulated response in `effects` of
#' \code{\link{simulate.laplace_fit}}.
#'
#' The random effects are drawn from their distribution at the estimated hyperparameters.
#' The simulated responses therefore vary between groups in the same way as responses from unobserved groups.
#'
#' @return A `laplace_effects` specification.
#' @seealso \code{\link{simulate.laplace_fit}}, \code{\link{estimated_effects}}
#' @examples
#' simulated_effects()
#' @export
simulated_effects <- function() {
  exact_arguments("simulated_effects")
  effects_class(name = "simulated_effects", values = list())
}

#' Quantile residuals
#'
#' Requests randomized quantile residuals (Dunn and Smyth, 1996) in `type` of \code{\link{residuals.laplace_fit}}.
#'
#' For a continuous observation \eqn{y} with estimated distribution function \eqn{F}, the quantile residual is
#' \eqn{r = \Phi^{-1}\bigl(F(y)\bigr)}, where \eqn{\Phi} is the distribution function of the standard Gaussian. For a
#' count \eqn{y}, \eqn{F(y)} is replaced by a value drawn from the uniform distribution between \eqn{P(Y < y)} and
#' \eqn{P(Y \le y)}, where \eqn{Y} follows the estimated distribution of the row. Ordered categories are treated as counts,
#' in the order of the categories. For a censored observation, \eqn{F(y)}
#' is replaced by a value drawn from the uniform distribution between the cumulative probabilities at the lower and upper
#' ends of the censored interval. When the model is correctly specified, the residuals are close to independent standard
#' Gaussian draws.
#'
#' For several responses with a multivariate Gaussian or Student t distribution, there is one residual for each response, in
#' which \eqn{F} is the distribution function of that response alone, and one for the whole row, in the column `joint`. For
#' a row with \eqn{D} responses \eqn{y}, estimated location \eqn{\mu} and estimated covariance matrix \eqn{S} (scale matrix
#' for the Student t), let \eqn{d^2 = (y - \mu)^\top S^{-1} (y - \mu)}. The residual of the row is
#' \eqn{\Phi^{-1}\bigl(G(d^2)\bigr)}, where \eqn{G} is the distribution function of a chi-squared variable with \eqn{D}
#' degrees of freedom for the Gaussian. For the Student t with \eqn{\nu} degrees of freedom, \eqn{G} is that of \eqn{D}
#' times an F variable with \eqn{D} and \eqn{\nu} degrees of freedom. A large residual of the row shows responses that are
#' far from their means or do not go together as in the other rows. When the estimated \eqn{\nu} is at most 2, these
#' residuals are refused.
#'
#' For \code{\link{multinomial_distrib}} and \code{\link{dirichlet_distrib}}, there is one residual for each category, the
#' reference included, and the column `joint`. A category alone has a binomial distribution in the first case and a beta
#' distribution in the second. For the residual of a row, let \eqn{q = \sum_k (y_k - m_k)^2 / m_k}, where \eqn{y_k} is the
#' response of category \eqn{k} and \eqn{m_k} its estimated mean. The value of \eqn{q} is compared with those of up to 500
#' rows drawn from the fitted model, at least 100 when the data have many rows. The residual is
#' \eqn{\Phi^{-1}(u)}, where \eqn{u} is the proportion of drawn rows with a smaller value, with a random part that makes it
#' uniform between 0 and 1 when the model is right.
#'
#' @param seed A whole number from `0` to `.Machine$integer.max` that fixes the random draws, or `NULL`. If `NULL` (the
#'   default), the seed is drawn from R's random number generator, so \code{\link{set.seed}} repeats the residuals. A
#'   continuous response without censoring uses no random numbers, except with \code{\link{dirichlet_distrib}}.
#'
#' @return A `laplace_residual_type` specification.
#' @references
#' Dunn, P. K. and Smyth, G. K. (1996). Randomized quantile residuals. *Journal of Computational and Graphical Statistics*,
#'   5(3), 236--244. \doi{10.1080/10618600.1996.10474708}
#' @seealso \code{\link{residuals.laplace_fit}}, \code{\link{response_residuals}}, \code{\link{pearson_residuals}}
#' @examples
#' quantile_residuals(seed = 1)
#' @export
quantile_residuals <- function(seed = NULL) {
  exact_arguments("quantile_residuals")
  residual_class(name = "quantile_residuals", values = list(seed = check_seed(seed, "`quantile_residuals()`")))
}

#' Response residuals
#'
#' Requests the difference between the observed response and its estimated mean in `type` of
#' \code{\link{residuals.laplace_fit}}.
#'
#' For an observation \eqn{y}, the response residual is \eqn{y - \mathrm{E}(Y)}, where \eqn{\mathrm{E}(Y)} is the
#' estimated mean of the response from \code{\link{moment_values}}. A censored observation has no response residual and
#' receives `NaN`.
#'
#' @return A `laplace_residual_type` specification.
#' @seealso \code{\link{residuals.laplace_fit}}, \code{\link{quantile_residuals}}, \code{\link{pearson_residuals}}
#' @examples
#' response_residuals()
#' @export
response_residuals <- function() {
  exact_arguments("response_residuals")
  residual_class(name = "response_residuals", values = list())
}

#' Pearson residuals
#'
#' Requests the standardized difference between the observed response and its estimated mean in `type` of
#' \code{\link{residuals.laplace_fit}}.
#'
#' For an observation \eqn{y}, the Pearson residual is \eqn{\bigl(y - \mathrm{E}(Y)\bigr) / \mathrm{sd}(Y)}, where
#' \eqn{\mathrm{E}(Y)} and \eqn{\mathrm{sd}(Y)} are the estimated mean and standard deviation of the response from
#' \code{\link{moment_values}}. A censored observation has no Pearson residual and receives `NaN`.
#'
#' @return A `laplace_residual_type` specification.
#' @seealso \code{\link{residuals.laplace_fit}}, \code{\link{quantile_residuals}}, \code{\link{response_residuals}}
#' @examples
#' pearson_residuals()
#' @export
pearson_residuals <- function() {
  exact_arguments("pearson_residuals")
  residual_class(name = "pearson_residuals", values = list())
}

#' Residuals of a model fit
#'
#' Computes the residuals of the observations to which a model was fitted by \code{\link{laplace}}.
#'
#' Random effects are evaluated at their estimates. In a model with a score-driven recursion or hidden states, the
#' distribution of each observation conditions on the earlier observations of its series. Several responses have
#' quantile residuals with the multivariate Gaussian and Student t distribs, \code{\link{multinomial_distrib}} and
#' \code{\link{dirichlet_distrib}}, and not with the others. A model with a copula has no residuals.
#'
#' In a model with \code{\link{mixture_distrib}} and `by`, the component is the same for all the rows of a level. The
#' distribution of each observation then conditions on the earlier rows of its level, in the order of the data: the
#' probability of each component starts at its weight and is updated with every row.
#'
#' For \code{\link{ordinal_distrib}}, the response and Pearson residuals have one column for each category, and the quantile
#' residuals have one column.
#'
#' @section Usage:
#' ```r
#' residuals(object, ..., type = quantile_residuals())
#' ```
#'
#' @param object A model fitted by \code{\link{laplace}}.
#' @param ... Additional arguments, which are not used. An argument here is an error.
#' @param type An object from \code{\link{quantile_residuals}}, \code{\link{response_residuals}}, or
#'   \code{\link{pearson_residuals}}.
#'
#' @return A data frame with one row for each row of the fit data, in their order, and the column `residual`. For a
#'   response with several columns there is one column for each response, such as `residual(y1)`, and the quantile
#'   residuals have the column `joint` for the whole row.
#' @seealso \code{\link{quantile_residuals}}, \code{\link{fitted.laplace_fit}}, \code{\link{simulate.laplace_fit}}
#' @examples
#' \dontrun{
#' m <- laplace_model(
#'   response = weight,
#'   distrib = gamma1_distrib(),
#'   formula = list(mu ~ 1 + Time + random(1 | Chick))
#' )
#' f <- laplace(model = m, data = ChickWeight)
#' r <- residuals(object = f)
#' qqnorm(r$residual)
#' residuals(object = f, type = pearson_residuals())
#' }
#' @importFrom stats residuals
#' @name residuals.laplace_fit
S7::method(residuals, fit_class) <- function(object, ..., type = quantile_residuals()) {
  where <- "`residuals()`"
  refuse_dots("residuals()", ...)
  check_object(type, residual_class, "type", where, "quantile_residuals()")
  kind <- sub("_residuals$", "", type@name)
  if (S7::S7_inherits(object@data$model@distrib, copula_class)) {
    stop_laplace(
      "not_available", "a model with a copula has no residuals in this version.", where = where,
      "`plot()` with `what = simulation_plot()` compares the responses with simulated ones."
    )
  }
  if (kind == "quantile") {
    law <- base_law(object@data$model@distrib)@name
    if (law == "ordinal") return(ordinal_residuals(object, type@values$seed))
    if (law %in% c("mvgaussian1", "mvgaussian2", "mvstudent_t1", "mvstudent_t2") && all(names(response_roles(object@data$model@response)) == "y")) {
      return(vector_residuals(object, startsWith(law, "mvstudent"), where))
    }
    if (law %in% c("multinomial", "dirichlet")) return(category_residuals(object, law == "multinomial", type@values$seed))
  }
  ask <- function(seed = NULL) ask_fit(object, "residuals", kind = kind, seed = seed, where = where)$residuals
  steps <- kind == "quantile" && isTRUE(univariate_laws[[base_law(object@data$model@distrib)@name]]$discrete)
  table <- ask(type@values$seed %||% if (steps) new_seed())
  # only a step of the distribution function reads the seed, and only then the generator of R is used
  if (kind == "quantile" && !steps && is.null(type@values$seed) && !identical(table$probability_below, table$probability_at_most)) {
    table <- ask(new_seed())
  }
  as.data.frame(table[startsWith(names(table), "residual")], optional = TRUE)
}

# The quantile residuals of ordered categories, as those of a count: a response residual is 1 - p in the observed category and -p in
# the others, where p is the probability of the category.
ordinal_residuals <- function(object, seed) {
  r <- as.matrix(residuals(object, type = response_residuals()))
  observed <- max.col(r, ties.method = "first")
  below <- rowSums(-r * (col(r) < observed))
  above <- rowSums(-r * (col(r) > observed))
  data.frame(residual = with_seed(seed, residual_of_step(below, above, 1 - below - above)))
}

# The residual of a value whose distribution function jumps by `own`, with the probabilities of the smaller and of the larger values.
residual_of_step <- function(below, above, own) {
  # rounding can leave nothing to a value that is very improbable
  own <- pmax(own, .Machine$double.eps)
  # from the nearer end, where the probabilities have all their digits
  ifelse(below <= above, 1, -1) * stats::qnorm(pmin(below, above) + stats::runif(length(own)) * own)
}

# From the smaller of the two tails, given as logarithms, so that no residual is infinite.
residual_of_tails <- function(below, above) {
  ifelse(below < above, stats::qnorm(below, log.p = TRUE), stats::qnorm(above, lower.tail = FALSE, log.p = TRUE))
}

# `made` with random numbers from `seed`: the generator of the session goes on as if nothing had been drawn.
with_seed <- function(seed, made) {
  if (is.null(seed)) seed <- new_seed()
  before <- get0(".Random.seed", envir = globalenv(), inherits = FALSE)
  on.exit(if (is.null(before)) rm(".Random.seed", envir = globalenv()) else assign(".Random.seed", before, envir = globalenv()))
  set.seed(seed)
  made
}

# The quantile residuals of the counts or of the shares of several categories: a column for each, binomial or beta by itself, and
# `joint` from the distance between the row and its mean, which has no simple distribution: its rank among those of simulated rows.
category_residuals <- function(object, counts, seed) {
  r <- as.matrix(residuals(object, type = response_residuals()))
  mean <- as.matrix(fitted(object, what = moment_values(names = "mean")))
  y <- r + mean
  n <- nrow(y)
  size <- ncol(y)
  if (counts) {
    y <- round(y)
    trials <- round(rowSums(mean))
    p <- as.matrix(fitted(object, what = category_values()))
    # the category k has what the ones before it leave
    left <- pmax(1 - cbind(0, t(apply(p, 1L, cumsum)))[, seq_len(size), drop = FALSE], p)
    draw <- function() {
      x <- matrix(0, n, size)
      rest <- trials
      for (k in seq_len(size - 1L)) {
        x[, k] <- stats::rbinom(n, rest, ifelse(p[, k] > 0, p[, k] / left[, k], 0))
        rest <- rest - x[, k]
      }
      x[, size] <- rest
      x
    }
  } else {
    shape <- mean * fitted(object, what = parameter_values(names = "phi"))[[1L]]
    draw <- function() {
      x <- matrix(pmax(stats::rgamma(n * size, shape), .Machine$double.xmin), n)
      x / rowSums(x)
    }
  }
  distance <- function(v) rowSums(ifelse(mean > 0, (v - mean)^2 / mean, 0))
  out <- as.data.frame(r, optional = TRUE)
  with_seed(seed, {
    out[] <- if (counts) {
      residual_of_step(stats::pbinom(y - 1, trials, p), stats::pbinom(y, trials, p, lower.tail = FALSE), stats::dbinom(y, trials, p))
    } else {
      tail <- function(lower) stats::pbeta(y, shape, rowSums(shape) - shape, lower.tail = lower, log.p = TRUE)
      residual_of_tails(tail(TRUE), tail(FALSE))
    }
    own <- distance(y)
    # the rank with a random part is uniform with any number of simulated rows
    draws <- min(500, max(100, 5e6 %/% n))
    below <- equal <- numeric(n)
    for (i in seq_len(draws)) {
      other <- distance(draw())
      below <- below + (other < own)
      equal <- equal + (other == own)
    }
    out$joint <- residual_of_step(below / (draws + 1), (draws - below - equal) / (draws + 1), (equal + 1) / (draws + 1))
    out
  })
}

# The quantile residuals of several Gaussian or Student t responses: one column for each response, from its own distribution, and
# `joint` from the distance of the whole row from its mean, whose squared value is chi-squared, or F times the number of responses.
vector_residuals <- function(object, student, where) {
  r <- as.matrix(residuals(object, type = pearson_residuals()))
  nu <- if (student) fitted(object, what = parameter_values(names = "nu"))[[1L]] else Inf
  if (any(nu <= 2)) {
    stop_laplace(
      "not_available", "the estimated `nu` is at most 2 in some rows, and the quantile residuals of several responses need `nu` above 2 in this version.",
      where = where
    )
  }
  # from the standard deviation to the scale
  if (student) r <- r * sqrt(nu / (nu - 2))
  size <- ncol(r)
  correlations <- as.matrix(fitted(object, what = correlation_values()))
  # one factorization for all the rows with the same correlations
  squared <- numeric(nrow(r))
  for (rows in split(seq_len(nrow(r)), match(data.frame(t(correlations)), data.frame(t(unique(correlations)))))) {
    m <- diag(size)
    # they come as (1, 2), (1, 3), (2, 3), (1, 4), ...
    m[upper.tri(m)] <- correlations[rows[1L], ]
    m <- m + t(m) - diag(size)
    squared[rows] <- colSums(backsolve(chol(m), t(r[rows, , drop = FALSE]), transpose = TRUE)^2)
  }
  tails <- function(p) residual_of_tails(p(TRUE), p(FALSE))
  out <- as.data.frame(r, optional = TRUE)
  if (student) out[] <- lapply(out, function(v) tails(function(lower) stats::pt(v, nu, lower.tail = lower, log.p = TRUE)))
  out$joint <- tails(function(lower) {
    if (student) stats::pf(squared / size, size, nu, lower.tail = lower, log.p = TRUE) else stats::pchisq(squared, size, lower.tail = lower, log.p = TRUE)
  })
  out
}

#' Simulate responses from a model fit
#'
#' Draws new responses from a model fitted by \code{\link{laplace}} at the parameter estimates.
#'
#' By default the random effects of the groups are drawn again for each simulated response, as in
#' \code{\link{simulated_effects}}. All other coefficients, including those of smooths and penalized terms, stay at their
#' estimates. In a mixture with `by`, each group has one component in each simulated response. With
#' \code{\link{simulated_effects}}, `newdata` can contain groups that the fit does not have, but not more groups than the
#' fit.
#'
#' In a model with \code{\link{gas}} or \code{\link{hidden_markov_distrib}}, the rows of each series are drawn one after the
#' other in the order of time, each given the responses already drawn. A simulated series therefore follows its own path and
#' not that of the observed one.
#'
#' @section Usage:
#' ```r
#' simulate(object, nsim = 1, seed = NULL, ..., newdata = NULL, effects = simulated_effects())
#' ```
#'
#' @param object A model fitted by \code{\link{laplace}}.
#' @param nsim A whole number from `1` to `1e6` for the number of simulated responses.
#' @param seed A whole number from `0` to `.Machine$integer.max` that fixes the random draws, or `NULL`. If `NULL` (the
#'   default), the seed is drawn from R's random number generator, so \code{\link{set.seed}} repeats the simulation.
#' @param ... Additional arguments, which are not used. An argument here is an error.
#' @param newdata A data frame, a named list of columns with the same number of rows, or `NULL`. If `NULL` (the default),
#'   uses the rows of the fit; `NULL` is refused when the fit used `laplace_control(keep_data = FALSE)`. Missing values are
#'   refused. With \code{\link{multinomial_distrib}}, `newdata` has the columns of the response too: their sum is the number
#'   of trials of each simulated row.
#' @param effects An object from \code{\link{simulated_effects}} or \code{\link{estimated_effects}}. Other effects
#'   specifications are refused.
#'
#' @return A data frame with one row for each row of the data and one column for each simulated response, `sim_1`, `sim_2`,
#'   and so on. For a response with several columns the names are such as `sim_1(y1)`. An ordinal response returns ordered
#'   factors with the levels of the response. The attribute `seed` stores the seed that was used.
#' @seealso \code{\link{simulated_effects}}, \code{\link{estimated_effects}}, \code{\link{predict.laplace_fit}},
#'   \code{\link{residuals.laplace_fit}}, \code{\link{simulate.laplace_model}}
#' @examples
#' \dontrun{
#' m <- laplace_model(
#'   response = weight,
#'   distrib = gamma1_distrib(),
#'   formula = list(mu ~ 1 + Time + random(1 | Chick))
#' )
#' f <- laplace(model = m, data = ChickWeight)
#' simulate(object = f, nsim = 3, seed = 1)
#' simulate(object = f, nsim = 3, seed = 1, effects = estimated_effects())
#' }
#' @importFrom stats simulate
#' @name simulate.laplace_fit
S7::method(simulate, fit_class) <- function(object, nsim = 1, seed = NULL, ..., newdata = NULL,
                                            effects = simulated_effects()) {
  where <- "`simulate()`"
  refuse_dots("simulate()", ...)
  nsim <- check_number(nsim, "nsim", where, lower = 1, upper = 1e6, whole = TRUE)
  seed <- check_seed(seed, where)
  check_object(effects, effects_class, "effects", where, "simulated_effects()")
  if (!effects@name %in% c("simulated_effects", "estimated_effects")) {
    stop_laplace(
      "invalid_value", "`effects` must be `simulated_effects()` or `estimated_effects()`.", where = where, argument = "effects"
    )
  }
  asked <- rows_to_predict(object, newdata, where)
  if (is.null(seed)) seed <- new_seed()
  out <- drawn_responses(object, asked$made, nsim, seed, effects, where)
  out <- named_draws(out, response_labels(object@data), nsim)
  out <- left_out_rows(out, asked$made$undetermined, object, where)
  if (is.character(asked$row_names)) rownames(out) <- asked$row_names
  attr(out, "seed") <- seed
  out
}

# The draws of the library, as a table with the names of R; `labels`, those of an ordered response.
named_draws <- function(out, labels, nsim) {
  names(out) <- sub("^draw\\[([0-9]+)\\]", "sim_\\1", names(out))
  if (!is.null(labels)) {
    # one column of 0 and 1 for each category of each simulated response
    drawn <- array(unlist(out), dim = c(length(out[[1L]]), length(labels), nsim))
    out <- lapply(seq_len(nsim), function(k) {
      factor(labels[max.col(matrix(drawn[, , k], ncol = length(labels)), ties.method = "first")], levels = labels, ordered = TRUE)
    })
    names(out) <- paste0("sim_", seq_len(nsim))
  }
  as.data.frame(out, optional = TRUE)
}

#' Simulate responses from a model description
#'
#' Draws simulated responses from an unfitted model built by \code{\link{laplace_model}}, at coefficients and
#' hyperparameters given by the user. A hyperparameter is a parameter of the distribution of the random effects.
#'
#' For each simulated response, new group random effects are drawn from their distribution at the hyperparameters in
#' `coefficients` and any held hyperparameters. All other coefficients stay at their given values. In each row of `data`,
#' each parameter of the response distrib is evaluated from its equation at those coefficients and random effects. The
#' response of each row is then drawn from that distrib. A censored response is drawn from the distrib before censoring.
#' With \code{\link{gas}} or \code{\link{hidden_markov_distrib}}, the rows of each series are drawn one after the other, each
#' given the responses already drawn. A model with break-points (\code{\link{seg}}, \code{\link{jump}}, or
#' \code{\link{jseg}}), \code{\link{box_cox_response}} or \code{\link{yeo_johnson_response}} is refused.
#'
#' @section Usage:
#' ```r
#' simulate(object, nsim = 1, seed = NULL, ..., data, coefficients)
#' ```
#'
#' @param object A model built by \code{\link{laplace_model}}.
#' @param nsim A whole number from `1` to `1e6` for the number of simulated responses.
#' @param seed A whole number from `0` to `.Machine$integer.max` that fixes the random draws, or `NULL`. If `NULL` (the
#'   default), the seed is drawn from R's random number generator, so \code{\link{set.seed}} repeats the simulation.
#' @param ... Additional arguments, which are not used. An argument here is an error.
#' @param data A data frame, or a named list of columns with the same number of rows, with the explanatory variables of
#'   the model. The response column can be left out, except for an ordinal response, a multinomial response, and shares.
#'   When a response column is present, its values are not used, except the levels of a factor.
#' @param coefficients A named numeric vector with one value for each coefficient, including those of smooths, and for
#'   each hyperparameter of the random effects, named as in \code{\link{coefficient_names}}. The
#'   coefficients of a smooth are named as `mu:s(x):unpenalized[1]`, `mu:s(x):basis[1]`, `mu:s(x):basis[2]`, and so on, as
#'   in `coef()` with `all = TRUE`. They multiply functions that depend on the rows of `data`, so the numbers of a fit give
#'   the same curve only with the rows of that fit. Coefficients are on the
#'   link scale of their equation, as in `coef()`: when a standard deviation parameter such as `sigma` has a log link,
#'   a value of `0.5` is given as `log(0.5)`. Hyperparameters of the random effects are on their natural scale.
#'   Quantities that are held by `fixed` in \code{\link{laplace_model}} must not be given; supplying them is an error.
#'
#' @return A data frame with one row for each row of `data` and one column for each simulated response, `sim_1`, `sim_2`,
#'   and so on. For a response with several columns the names are such as `sim_1(y1)`. An ordinal response returns ordered
#'   factors with the levels of the response. The attribute `seed` stores the seed that was used.
#' @seealso \code{\link{laplace_model}}, \code{\link{coefficient_names}}, \code{\link{simulate.laplace_fit}}
#' @examples
#' \dontrun{
#' m <- laplace_model(
#'   response = y,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 1 + x + random(1 | g))
#' )
#' d <- data.frame(x = rep(0:9, times = 20), g = gl(20, 10))
#' b <- c(
#'   "mu:(Intercept)" = 1, "mu:x" = 0.5, "mu:random(1 | g):sigma" = 0.8,
#'   "sigma:(Intercept)" = log(0.5)
#' )
#' simulate(object = m, nsim = 3, seed = 1, data = d, coefficients = b)
#' }
#' @name simulate.laplace_model
S7::method(simulate, model_class) <- function(object, nsim = 1, seed = NULL, ..., data, coefficients) {
  where <- "`simulate()`"
  refuse_dots("simulate()", ...)
  nsim <- check_number(nsim, "nsim", where, lower = 1, upper = 1e6, whole = TRUE)
  seed <- check_seed(seed, where)
  check_required(missing(data), "data", where)
  check_required(missing(coefficients), "coefficients", where)
  need_library()
  coefficients <- check_values(coefficients, "coefficients", where)
  asked <- plan_of_simulation(object, data, where)
  # the coefficients of smooths and of penalized terms have a name only in the plan
  known <- names(coefficients) %in% coefficient_paths(asked$plan$coefficients, asked$request$names)
  asked$request$start <- c(coefficients[known], if (!all(known)) check_start(coefficients[!known], asked$request$data, where, "coefficients"))
  check_all_given(asked$request, asked$plan, where)
  if (is.null(seed)) seed <- new_seed()
  request <- list(
    format = 1, draws = nsim, seed = seed,
    values = values_at_places(asked$request, asked$plan, where, "coefficients", "value")
  )
  made <- asked$request$data
  out <- from_library(.Call(
    C_simulate_model, asked$request$description, lapply(made$columns, stored_as_double), lapply(made$matrices, stored_as_double),
    json_text(request)
  ), where)$simulation
  out <- named_draws(out, response_labels(list(model = made$model, columns = made$columns)), nsim)
  if (is.data.frame(data)) attr(out, "row.names") <- attr(data, "row.names")
  attr(out, "seed") <- seed
  out
}

# Every number that is not held and is not an effect of a group, which is drawn, needs its value.
check_all_given <- function(request, plan, where) {
  drawn <- coefficient_kinds(plan$coefficients, request) == "random effects"
  own <- plan$coefficients[!drawn, ]
  hyper <- plan$hyperparameters
  paths <- hyperparameter_paths(hyper, request$names)
  needed <- unique(c(coefficient_paths(own, request$names), equation_places(hyper, request)$path, paths$path[
    hyper$state == "estimate" & !paths$equation &
      term_key(hyper$equation, hyper$term) %in% term_key(plan$coefficients$equation, plan$coefficients$term)[drawn]
  ]))
  absent <- setdiff(needed, names(request$start))
  if (length(absent) == 0L) return(invisible(NULL))
  shown <- quoted(absent[seq_len(min(length(absent), 10L))])
  more <- length(absent) - 10L
  stop_laplace(
    "missing_statement",
    paste0("`coefficients` has no value for ", shown, if (more > 0L) paste0(" and ", more, " more"), "."),
    "It needs one for each coefficient, and for each hyperparameter of the random effects, that is not in `fixed`.", where, "coefficients"
  )
}

# The request and the plan of the model on `data`. The library plans a fit, which needs a response: where
# `data` has none, or one with values that the distrib does not take, it is a column of 1, or of 0.5.
# ponytail: a distrib that takes neither, such as one of values above 2, needs a column of the response in `data`.
plan_of_simulation <- function(object, data, where) {
  columns <- unlist(response_roles(object@response))
  present <- all(columns %in% names(data))
  try_with <- function(value) {
    if (!is.null(value)) data[columns] <- rep(list(rep(value, NROW(data[[1L]]))), length(columns))
    request <- fit_request(model = object, data = data, where = where)
    start_library(request$threads)
    list(request = request, plan = check_request(request, where))
  }
  for (value in c(if (present) list(NULL), 1, 0.5)) {
    answer <- tryCatch(try_with(value), laplace_error = function(e) e)
    if (!inherits(answer, "error")) return(answer)
    if (!identical(answer$code, "outside_support") && !any(columns %in% answer$column)) stop(answer)
  }
  stop_laplace(
    "missing_statement", paste0("`data` must have the column ", quoted(columns), ", with values that the distrib allows."),
    "The values are not used.", where, "data"
  )
}

drawn_responses <- function(f, made, draws, seed, effects, where) {
  fitted <- effects@name == "estimated_effects"
  ask_fit(
    f, "simulation", draws = draws, seed = seed, effects = if (fitted) "fitted" else "drawn",
    new_levels = if (!fitted || effects@values$new_levels) "at_zero" else "refuse", data = made, where = where
  )$simulation
}

# The levels of an ordinal response, whose draws are the numbers of its categories.
response_labels <- function(data) {
  if (data$model@distrib@name != "ordinal") return(NULL)
  y <- data$columns[[unlist(response_roles(data$model@response))[[1L]]]]
  if (is.factor(y)) levels(y)
}

check_seed <- function(seed, where) {
  if (is.null(seed)) return(NULL)
  check_number(seed, "seed", where, lower = 0, upper = .Machine$integer.max, whole = TRUE)
}

new_seed <- function() sample.int(n = .Machine$integer.max, size = 1L)

# The columns of the moments and of the quantiles asked for in `what`, from the answer of the library.
columns_of_response <- function(table, w) {
  table <- as.list(table)
  own <- function(kind) table[grep(paste0("^", kind, "(\\([^)]*\\))?$"), names(table))]
  if (w@name == "quantile_values") {
    out <- own("quantile")
    at <- as.numeric(sub("^quantile\\((.*)\\)$", "\\1", names(out)))
    in_table <- names(out)[vapply(w@values$probabilities, function(p) which.min(abs(at - p)), 1L)]
    return(with_errors(sprintf("quantile(%s)", format_each(w@values$probabilities)), table[in_table], table[error_name(in_table)]))
  }
  do.call(c, lapply(w@values$names, function(nm) {
    out <- own(if (nm == "standard_deviation") "variance" else nm)
    errors <- table[error_name(names(out))]
    if (nm != "standard_deviation") return(with_errors(names(out), out, errors))
    roots <- lapply(out, sqrt)
    errors <- Map(function(error, root) if (!is.null(error)) error / (2 * root), errors, roots)
    with_errors(sub("^variance", nm, names(out)), roots, errors)
  }))
}

error_name <- function(column) paste0(column, ".standard_error")

# The columns with their names in R, and after them those of their standard errors, where the library gave them.
with_errors <- function(names, values, errors) {
  errors <- stats::setNames(errors, error_name(names))
  c(stats::setNames(values, names), errors[!vapply(errors, is.null, TRUE)])
}

# The scale of the interval of a moment or of a quantile, so that its ends are values that the quantity can have.
link_of_response_quantity <- function(name, m) {
  if (grepl("^(variance|standard_deviation)", name)) return(log_link())
  ends <- possible_values(m@distrib)
  if (ends[1L] >= 0 && ends[2L] <= 1) logit_link() else if (ends[1L] >= 0) log_link() else NULL
}

# A copula has the whole line here: its responses have a distrib each.
possible_values <- function(d) {
  line <- c(-Inf, Inf)
  if (is_vector_distrib(d)) return(if (d@name %in% c("ordinal", "multinomial", "dirichlet")) c(0, 1) else line)
  ends <- line
  points <- NULL
  while (!is.null(d@values$distrib)) {
    if (d@name == "transformed") return(line)
    if (d@name == "truncated") ends <- c(max(ends[1L], d@values$lower), min(ends[2L], d@values$upper))
    if (d@name == "adjusted") points <- c(points, d@values$at)
    d <- d@values$distrib
  }
  support <- univariate_laws[[d@name]]$support
  range(max(ends[1L], support[1L]), min(ends[2L], support[2L]), points)
}

quantity_of_response <- function(w) w@name %in% c("moment_values", "quantile_values")

# In a group taken at random, a quantile or a variance is not a mean over the groups.
needs_draws <- function(w) w@name == "quantile_values" || (w@name == "moment_values" && !identical(w@values$names, "mean"))

# The moments and the quantiles of the response of a group taken at random: a mean over the groups for the mean, 4000 draws
# of the response for the others, a thousand rows at a time.
averaged_columns <- function(f, made, w, where, draws = 4000L) {
  probabilities <- w@values$probabilities
  seed <- new_seed()
  rows <- seq_len(made$rows)
  parts <- lapply(split(rows, (rows - 1L) %/% 1000L), function(i) {
    here <- list(
      columns = lapply(made$columns, function(x) if (is.matrix(x)) x[i, , drop = FALSE] else x[i]),
      matrices = made$matrices, rows = length(i)
    )
    y <- drawn_responses(f, here, draws, (seed + i[1L]) %% .Machine$integer.max, simulated_effects(), where)
    of <- sub("^draw\\[[0-9]+\\]", "", names(y))
    do.call(cbind, lapply(unique(of), function(part) {
      y <- do.call(cbind, y[of == part])
      out <- if (is.null(probabilities)) moments_of_draws(y) else quantiles_of_draws(y, probabilities)
      colnames(out) <- if (is.null(probabilities)) {
        c(paste0(c("variance", "standard_deviation"), part), paste0(c("variance", "standard_deviation"), part, ".simulation_error"))
      } else {
        c(sprintf("quantile(%s)", format_each(probabilities)), sprintf("quantile(%s).simulation_error", format_each(probabilities)))
      }
      out
    }))
  })
  out <- do.call(rbind, parts)
  as.list(as.data.frame(out, optional = TRUE))
}

format_each <- function(x) vapply(x, format, "", digits = 15L)

moments_of_draws <- function(y) {
  n <- ncol(y)
  centred <- y - rowMeans(y)
  v <- rowSums(centred^2) / (n - 1)
  error <- sqrt(pmax(rowMeans(centred^4) - v^2, 0) / n)
  cbind(v, sqrt(v), error, error / (2 * sqrt(v)))
}

# The error of a quantile by its order statistics: half the distance of those one standard error of the probability away.
quantiles_of_draws <- function(y, p) {
  n <- ncol(y)
  half <- sqrt(p * (1 - p) / n)
  at <- function(q) pmin(pmax(ceiling(n * q), 1L), n)
  sorted <- matrix(t(apply(y, 1L, sort)), nrow(y))
  cbind(sorted[, at(p), drop = FALSE], (sorted[, at(p + half), drop = FALSE] - sorted[, at(p - half), drop = FALSE]) / 2)
}
