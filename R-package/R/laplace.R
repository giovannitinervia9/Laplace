#' Fit a distributional regression model
#'
#' Fits a model built by \code{\link{laplace_model}} to data.
#'
#' The coefficients are estimated by maximizing the log-likelihood minus the penalties.
#' The hyperparameters are the smoothing parameters, the standard deviations of random effects, and the other
#' parameters
#' of the penalties. They are estimated by maximizing the marginal likelihood (Wood, 2011), in which the penalized
#' coefficients are integrated out by Laplace's approximation (Tierney and Kadane, 1986; Skaug and Fournier, 2006).
#' The rate of a sparse penalty, such as \code{\link{lasso}}, is instead chosen among candidate values by BIC (Wang,
#' Li
#' and Tsai, 2007), AIC, or cross-validation (Stone, 1974).
#' A model without hyperparameters to estimate is fitted by maximizing the log-likelihood minus the penalties alone.
#'
#' A missing value (`NA`) in any column that the model reads is an error.
#' A fit that does not converge returns the fitted object together with a warning of class
#' `laplace_warning_not_converged`; see \code{\link{convergence}}.
#'
#' @param model A model built by \code{\link{laplace_model}}.
#' @param data A data frame, or a named list of columns with the same number of rows, where a column may be a matrix.
#' @param weights An unquoted name of a column in `data` with row weights \eqn{w_i}, or `NULL`. The log-likelihood of
#'   row \eqn{i} is multiplied by \eqn{w_i}. With `NULL`, every weight is 1. Weights on models with `gas()` or
#'   \code{\link{hidden_markov_distrib}} are refused.
#' @param outer_criterion An object from \code{\link{ml}} or \code{\link{reml}}, or `NULL`: the likelihood that
#'   estimates the
#'   hyperparameters. With \code{\link{ml}}, the unpenalized coefficients and the unpenalized part of each smooth are
#'   estimated together with the hyperparameters; with \code{\link{reml}}, those of the mean are integrated out as well. When the positions
#'   of
#'   break-points have random effects, \code{\link{reml}} is accepted only for a model with one term of
#'   one or two break-points, \code{\link{gaussian1_distrib}}, and no `weights`, and `NULL` is not accepted. In the other models, `NULL` is
#'   accepted only
#'   when every hyperparameter is held or chosen among candidate values and no hyperparameter has an equation.
#' @param sparse_criterion An object from \code{\link{bic}}, \code{\link{aic}}, or \code{\link{cv}} that chooses the
#'   rate of a sparse penalty among its candidate values: the candidate with the smallest value is
#'   kept. \code{\link{bic}} and \code{\link{aic}} use the conditional log-likelihood. The argument is ignored when no
#'   rate is chosen this way. Calling \code{\link{aic}} with
#'   `k` other than `2` is refused, and so are \code{\link{bic}} and \code{\link{aic}} when the rate of
#'   `group_lasso()` is chosen among candidate values.
#' @param start A named numeric vector (or named list of single finite numbers) with starting values for names from
#'   \code{\link{coefficient_names}}, or `NULL`. Coefficients are on the link scale and hyperparameters are on their
#'   natural scale. Omitted quantities receive automatic starting values. Names that the model does not have or that are
#'   held, names of whole equations or terms, and values outside the domain are refused.
#' @param control Computational options from \code{\link{laplace_control}}.
#' @param device Execution device from \code{\link{cpu_device}}. \code{\link{gpu_device}} is refused because GPU support
#'   is not included in the package.
#' @param seed An integer from `0` to `.Machine$integer.max` for the random parts of a fit (the folds of
#'   \code{\link{cv}} and the starts of a mixture or hidden Markov model), or `NULL`. If `NULL`, a seed is drawn from
#'   R's random number generator.
#' @param verbose An integer from `0` to `3`: `0` prints nothing, `1` prints one line at the end, `2` prints one line
#'   per iteration of the main search, and `3` prints one line per iteration of every search.
#' @param compile `TRUE` or `FALSE`. With `TRUE` (the default), a distrib that the model needs and that the package
#'   does not have compiled is compiled first, as \code{\link{compile_distrib}} does: a message says so, it takes one to
#'   four minutes for each missing part, and later sessions of R find it ready. It needs `g++` (on Windows, that of
#'   Rtools45). With `FALSE`, such a model is an error.
#'
#' @section Saving a fitted model:
#' `saveRDS()` and `readRDS()` keep a fitted model whole, including when it is moved to another computer or sent to
#' processes of a cluster.
#' A saved model can be read only by the same version of the package; a different version raises an error.
#' The saved file holds the columns that the model read; `laplace_control(keep_data = FALSE)` leaves them out and keeps
#' only their ranges and factor levels.
#'
#' @return A `laplace_marginal_fit` object.
#' @references
#' Tierney, L. and Kadane, J. B. (1986). Accurate approximations for posterior moments and marginal densities. *Journal of
#' the American Statistical Association*, 81(393), 82--86. \doi{10.1080/01621459.1986.10478240}
#'
#' Skaug, H. J. and Fournier, D. A. (2006). Automatic approximation of the marginal likelihood in non-Gaussian
#' hierarchical models. *Computational Statistics & Data Analysis*, 51(2), 699--709.
#' \doi{10.1016/j.csda.2006.03.005}
#'
#' Wood, S. N. (2011). Fast stable restricted maximum likelihood and marginal likelihood estimation of semiparametric
#' generalized linear models. *Journal of the Royal Statistical Society Series B: Statistical Methodology*, 73(1), 3--36.
#' \doi{10.1111/j.1467-9868.2010.00749.x}
#'
#' Wang, H., Li, R. and Tsai, C. L. (2007). Tuning parameter selectors for the smoothly clipped absolute deviation method.
#' *Biometrika*, 94(3), 553--568. \doi{10.1093/biomet/asm053}
#'
#' Stone, M. (1974). Cross-validatory choice and assessment of statistical predictions. *Journal of the Royal Statistical
#' Society Series B: Statistical Methodology*, 36(2), 111--133. \doi{10.1111/j.2517-6161.1974.tb00994.x}
#' @seealso \code{\link{check_model}}, \code{\link{laplace_model}}, \code{\link{laplace_control}},
#'   \code{\link{convergence}}, \code{\link{ml}}
#' @examples
#' \dontrun{
#' m <- laplace_model(
#'   response = weight,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 1 + Time + random(1 | Chick))
#' )
#' f <- laplace(model = m, data = ChickWeight, outer_criterion = reml())
#' coef(object = f)
#' }
#' @export
laplace <- function(model, data, weights = NULL, outer_criterion = ml(information = observed_info()),
                    sparse_criterion = bic(), start = NULL, control = laplace_control(),
                    device = cpu_device(threads = NULL), seed = NULL, verbose = 0, compile = TRUE) {
  exact_arguments("laplace")
  where <- "`laplace()`"
  check_required(missing(model), "model", where)
  check_required(missing(data), "data", where)
  check_object(model, model_class, "model", where, "laplace_model()")
  weights <- column_text(capture_column(substitute(weights), parent.frame(), "weights", where))
  check_number(verbose, "verbose", where, lower = 0, upper = 3, whole = TRUE)
  check_flag(compile, "compile", where)
  request <- fit_request(
    model = model, data = data, weights = weights, outer_criterion = outer_criterion, sparse_criterion = sparse_criterion,
    start = start, control = control, device = device, seed = seed, where = where
  )
  request$library <- need_library()
  start_library(request$threads)
  result <- fit_or_compile(function() {
    if (verbose == 2 || !is.null(request$start)) {
      plan <- check_request(request, where)
      # the main search is the one of the criterion only when there is a criterion
      request$criterion <- value_of_row(plan$summary, "route") == "marginal_criterion"
      request$options <- options_with_start(request, plan, where)
    }
    run_fit(request, verbose, where)
  }, compile, where)
  handle <- new.env(parent = emptyenv())
  handle$fitted <- result$fit
  request$data$weighted_by <- weights
  request$data$censoring <- censoring_text(model@response, request$data$columns)
  f <- marginal_fit_class(
    model = model, call = sys.call(),
    options = list(outer_criterion = outer_criterion, sparse_criterion = request$rule, control = control, device = device,
                   seed = request$seed),
    data = if (control@values$keep_data) request$data else without_rows(request$data), names = request$names,
    versions = c(package = as.character(utils::packageVersion("laplace")), library = request$library), handle = handle
  )
  ended <- convergence(f)
  if (ended@state == "not_converged") {
    warning(warningCondition(
      paste0(where, ": the fit did not converge. ", ended@reason),
      class = c("laplace_warning_not_converged", "laplace_warning"), call = NULL
    ))
  }
  f
}

# The data of a fit that keeps no rows: of each column its range or its levels, which the curves and the tables read.
without_rows <- function(d) {
  d$columns <- lapply(d$columns, function(x) {
    if (is.factor(x)) factor(character(0), levels = levels(x)) else if (length(dim(x)) == 2L) x[0L, , drop = FALSE] else range(x)
  })
  d$weights <- NULL
  d$variables <- NULL
  d$without_rows <- TRUE
  d
}

#' Check how a model would be fitted
#'
#' Takes the fitting arguments of \code{\link{laplace}} and reports how the model would be fitted, or what is wrong, without
#' running the fit.
#'
#' Printing the returned object writes the model title followed by these summary lines:
#' - `rows`: the number of data rows that the model reads.
#' - `coefficients`: the total number of coefficients. When some unpenalized coefficients are estimated together with
#'   the hyperparameters, as with \code{\link{ml}}, their number is in parentheses.
#' - indented coefficient kind lines (when more than one kind is present): the counts of coefficients `without a penalty`,
#'   `penalized`, `of smooths`, and `random effects`.
#' - `hyperparameters`: the number of hyperparameters, with the counts of those that are `held` or `chosen on a path` in
#'   parentheses.
#' - `break-points` (when the model has break-point terms): the total number of break-points across `seg()`, `jump()`, and
#'   `jseg()` terms.
#' - `mixture components` or `hidden states` (when `distrib` is a mixture or hidden Markov distrib): the number of
#'   components or states.
#'
#' @param model A model built by \code{\link{laplace_model}}.
#' @param data A data frame, or a named list of columns with the same number of rows, where a column may be a matrix.
#' @param weights An unquoted name of a column in `data` with row weights \eqn{w_i}, or `NULL`. The log-likelihood of
#'   row \eqn{i} is multiplied by \eqn{w_i}. With `NULL`, every weight is 1. Weights on models with `gas()` or
#'   \code{\link{hidden_markov_distrib}} are refused.
#' @param outer_criterion An object from \code{\link{ml}} or \code{\link{reml}}, or `NULL`: the likelihood that
#'   estimates the
#'   hyperparameters. With \code{\link{ml}}, the unpenalized coefficients and the unpenalized part of each smooth are
#'   estimated together with the hyperparameters; with \code{\link{reml}}, those of the mean are integrated out as well. When the positions
#'   of
#'   break-points have random effects, \code{\link{reml}} is accepted only for a model with one term of
#'   one or two break-points, \code{\link{gaussian1_distrib}}, and no `weights`, and `NULL` is not accepted. In the other models, `NULL` is
#'   accepted only
#'   when every hyperparameter is held or chosen among candidate values and no hyperparameter has an equation.
#' @param sparse_criterion An object from \code{\link{bic}}, \code{\link{aic}}, or \code{\link{cv}} that chooses the
#'   rate of a sparse penalty among its candidate values: the candidate with the smallest value is
#'   kept. \code{\link{bic}} and \code{\link{aic}} use the conditional log-likelihood. The argument is ignored when no
#'   rate is chosen this way. Calling \code{\link{aic}} with
#'   `k` other than `2` is refused, and so are \code{\link{bic}} and \code{\link{aic}} when the rate of
#'   `group_lasso()` is chosen among candidate values.
#' @param start A named numeric vector (or named list of single finite numbers) with starting values for names from
#'   \code{\link{coefficient_names}}, or `NULL`. Coefficients are on the link scale and hyperparameters are on their
#'   natural scale. Omitted quantities receive automatic starting values. Names that the model does not have or that are
#'   held, names of whole equations or terms, and values outside the domain are refused.
#' @param control Computational options from \code{\link{laplace_control}}.
#' @param device Execution device from \code{\link{cpu_device}}. \code{\link{gpu_device}} is refused because GPU support
#'   is not included in the package.
#' @param seed An integer from `0` to `.Machine$integer.max` for the random parts of a fit (the folds of
#'   \code{\link{cv}} and the starts of a mixture or hidden Markov model), or `NULL`. If `NULL`, a seed is drawn from
#'   R's random number generator.
#'
#' @return A `laplace_check` object with slots `@route` (`"marginal_criterion"`, `"penalized_likelihood"`, or
#'   `"break_points"`), `@reason`, `@counts`, `@coefficients`, `@hyperparameters`, `@sizes`, `@options`, `@notes`
#'   (remarks about the model and the data), and `@title`.
#' @seealso \code{\link{laplace}}, \code{\link{laplace_model}}, \code{\link{coefficient_names}},
#'   \code{\link{laplace_control}}, \code{\link{ml}}
#' @examples
#' \dontrun{
#' m <- laplace_model(
#'   response = weight,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 1 + Time + random(1 | Chick))
#' )
#' check_model(model = m, data = ChickWeight)
#' }
#' @export
check_model <- function(model, data, weights = NULL, outer_criterion = ml(information = observed_info()),
                        sparse_criterion = bic(), start = NULL, control = laplace_control(),
                        device = cpu_device(threads = NULL), seed = NULL) {
  exact_arguments("check_model")
  where <- "`check_model()`"
  check_required(missing(model), "model", where)
  check_required(missing(data), "data", where)
  check_object(model, model_class, "model", where, "laplace_model()")
  weights <- column_text(capture_column(substitute(weights), parent.frame(), "weights", where))
  request <- fit_request(
    model = model, data = data, weights = weights, outer_criterion = outer_criterion, sparse_criterion = sparse_criterion,
    start = start, control = control, device = device, seed = seed, where = where
  )
  need_library()
  start_library(request$threads)
  plan <- check_request(request, where)
  options_with_start(request, plan, where)
  # one row for each coefficient, with the names of R
  hyper <- hyperparameter_rows(without_estimates(plan$hyperparameters), request$names)
  check_class(
    route = value_of_row(plan$summary, "route"), reason = value_of_row(plan$summary, "route_reason"),
    counts = model_counts(plan, request, hyper),
    coefficients = data.frame(
      name = c(coefficient_paths(plan$coefficients, request$names), equation_places(plan$hyperparameters, request)$path)
    ),
    hyperparameters = data.frame(
      name = hyper$name, state = c(estimate = "estimated", hold = "held", candidates = "chosen on a path")[hyper$state], row.names = NULL
    ), sizes = plan$counts, options = plan$summary,
    notes = unique(c(request$data$notes, plain_words(plan$remarks$text))), title = model_title(model)
  )
}

# What the model has to estimate, a row for each kind of thing; the rows with an indent divide the one above.
model_counts <- function(plan, request, hyper) {
  row <- function(what, count, detail = "") data.frame(what = what, count = count, detail = detail)
  equations <- equation_places(plan$hyperparameters, request)
  k <- c(coefficient_kinds(plan$coefficients, request), rep("of equations of hyperparameters", NROW(equations)))
  by_kind <- table(factor(k, levels = unique(k)))
  state <- hyper$state[!duplicated(hyper$name)]
  others <- c(sum(state == "hold"), sum(state == "candidates"))
  # the library counts the hyperparameters and the coefficients that its outer search moves
  outer <- plan$counts$count[plan$counts$what == "numbers on the criterion"] -
    sum(plan$hyperparameters$state == "estimate" & !hyperparameter_paths(plan$hyperparameters, request$names)$equation)
  outer <- if (value_of_row(plan$summary, "route") == "marginal_criterion") max(0, outer) else 0
  m <- request$data$model
  breaks <- 0L
  walk_model(m, function(eq, paths) eq, function(tm, paths) {
    if (tm@kind == "break_points") breaks <<- breaks + tm@values$npsi
    tm
  }, function(b, paths) b)
  mixed <- components_of(m@distrib)
  rbind(
    row("rows", nrow(plan$rows)),
    row("coefficients", length(k), if (outer > 0) paste(outer, "estimated with the hyperparameters") else ""),
    if (length(by_kind) > 1L) row(paste0("  ", names(by_kind)), as.integer(by_kind)),
    row("hyperparameters", length(state), paste(paste(others, c("held", "chosen on a path"))[others > 0], collapse = ", ")),
    if (breaks > 0L) row("break-points", breaks),
    if (!is.null(mixed)) row(if (m@distrib@name == "mixture") "mixture components" else "hidden states", mixed)
  )
}

# The kind of each coefficient of the plan.
coefficient_kinds <- function(table, request) {
  book <- request$names
  own <- book$terms[term_key(table$equation, table$term)]
  of_block <- !nzchar(table$equation) & !(table$term %in% names(book$columns))
  random_blocks <- names(Filter(function(b) b$kind == "random", request$data$model@blocks))
  own_blocks <- setdiff(names(book$effects), names(request$data$model@blocks))
  kind <- ifelse(is.na(own), "without a penalty", "penalized")
  kind[own %in% names(book$smooths)] <- "of smooths"
  kind[grepl(":random(", own, fixed = TRUE) | own %in% names(Filter(length, book$effects))] <- "random effects"
  # a term whose hyperparameters have equations is a block for the library
  kind[of_block] <- ifelse(table$term[of_block] %in% c(random_blocks, own_blocks), "random effects", "penalized")
  kind
}

without_estimates <- function(table) {
  table[c("estimate", "standard_error", "free_estimate", "free_standard_error")] <- rep(list(rep(NA_real_, nrow(table))), 4L)
  table
}

# The text of the options with the starting values, each at the place that the library gives it.
options_with_start <- function(request, plan, where) {
  if (is.null(request$start)) {
    return(request$options)
  }
  json_text(c(request$options_list, list(starts = values_at_places(request, plan, where, "start", "starting value"))))
}

# The values of `request$start`, each at the place that the library gives it.
values_at_places <- function(request, plan, where, argument, word) {
  hyper <- plan$hyperparameters
  hyper$path <- hyperparameter_paths(hyper, request$names)$path
  places <- rbind(equation_places(hyper, request), data.frame(
    path = c(coefficient_paths(plan$coefficients, request$names), hyper$path),
    parameter = c(plan$coefficients$equation, hyper$equation),
    term = c(plan$coefficients$term, hyper$term),
    label = c(plan$coefficients$label, paste0(ifelse(nzchar(hyper$part), paste0(hyper$part, ", "), ""), hyper$name))
  ))
  paths <- hyperparameter_paths(hyper, request$names)
  request$start <- with_free_correlations(request$start, hyper, paths$pair, where, argument)
  request$start <- with_free_correlations(request$start, hyper, paths$covariance, where, argument, "covariance matrix", cholesky_numbers)
  starts <- lapply(names(request$start), function(nm) {
    rows <- which(places$path == nm)
    if (length(rows) == 0L) {
      stop_laplace(
        "invalid_value", paste0("`", nm, "` takes no ", word, ": it has an equation, or its value is another quantity of the model."),
        where = where, argument = argument
      )
    }
    value <- request$start[[nm]]
    lapply(rows, function(i) {
      precision <- identical(sub("^.*:", "", nm), "precision")
      if (nm %in% paths$path[paths$partial]) value <- atanh(value)
      c(as.list(places[i, c("parameter", "term", "label")]), list(value = if (precision) 1 / sqrt(value) else value))
    })
  })
  unlist(starts, recursive = FALSE)
}

# The library takes the correlations of three columns or more through other numbers, which need all those of the matrix.
# The same for the entries of a covariance matrix.
with_free_correlations <- function(start, hyper, pair, where, argument, matrix = "correlation matrix", numbers = NULL) {
  for (owner in unique(term_key(hyper$equation, hyper$term)[pair])) {
    nms <- unique(hyper$path[pair & term_key(hyper$equation, hyper$term) == owner])
    if (!any(nms %in% names(start))) next
    absent <- setdiff(nms, names(start))
    if (length(absent) > 0L) {
      stop_laplace(
        "missing_statement", paste0("`", argument, "` has no value for ", quoted(absent), "."),
        paste0(if (is.null(numbers)) "The correlations of three columns or more" else "The entries of a covariance matrix", " need a value each."), where, argument
      )
    }
    free <- (if (!is.null(numbers)) numbers else if (grepl(":cor\\[lag 1\\]$", nms[1L])) free_lag_correlations else free_correlations)(unlist(start[nms]))
    if (is.null(free)) {
      stop_laplace(
        "invalid_value", paste0("`", argument, "`: no ", matrix, " has these values of ", quoted(nms), "."), where = where, argument = argument
      )
    }
    start[nms] <- free
  }
  start
}

check_request <- function(request, where) {
  from_library(.Call(
    C_check_fit, request$description, lapply(request$data$columns, stored_as_double),
    lapply(request$data$matrices, stored_as_double), request$options
  ), where)
}

# The value of a row in a table of `name`, `text` and `number`.
value_of_row <- function(table, name) {
  i <- match(name, table$name)
  if (is.na(table$number[i])) table$text[i] else table$number[i]
}

# What the library is given for a fit: `data`, by model_data(); `description` and `options`, two texts; and what R keeps:
# `start`, by the names of the model, `control`, and `criterion`, whether the fit searches over the numbers of a criterion.
# `weights` is the name of a column. `made` is what model_data() gave already, in place of `data`.
fit_request <- function(model, data, weights = NULL, outer_criterion = ml(), sparse_criterion = bic(), start = NULL,
                        control = laplace_control(), device = cpu_device(), seed = NULL, where, made = NULL) {
  if (S7::S7_inherits(outer_criterion, sparse_criterion_class)) {
    stop_laplace(
      "invalid_value", paste0("`", outer_criterion@name, "()` is not an `outer_criterion`: it chooses the `lambda` of `lasso()` and of the similar terms."),
      paste0("Write `sparse_criterion = ", outer_criterion@name, "()`."), where, "outer_criterion"
    )
  }
  if (!is.null(outer_criterion)) {
    check_object(outer_criterion, outer_criterion_class, "outer_criterion", where, "ml()` or `reml()")
  }
  if (S7::S7_inherits(sparse_criterion, outer_criterion_class)) {
    stop_laplace(
      "not_available",
      paste0("`", sparse_criterion@name, "()` cannot choose the `lambda` of `lasso()` and of the similar terms in this version."),
      "Use `bic()`, `aic()` or `cv()`.", where, "sparse_criterion"
    )
  }
  check_object(sparse_criterion, sparse_criterion_class, "sparse_criterion", where, "bic()`, `aic()` or `cv()")
  check_object(control, control_class, "control", where, "laplace_control()")
  check_object(device, device_class, "device", where, "cpu_device()")
  if (device@name == "gpu_device") {
    stop_laplace(
      "not_available", "the library for the GPU is not part of this version of the package.", where = where,
      argument = "device"
    )
  }
  if (!is.null(seed)) {
    seed <- check_number(seed, "seed", where, lower = 0, upper = .Machine$integer.max, whole = TRUE)
  }
  threads <- device@values$threads
  if (is.null(threads)) {
    threads <- check_threads(getOption("laplace.threads"), where, "options(laplace.threads)")
  }

  traits <- fit_traits(model)
  if (!is.null(weights) && (traits$gas || traits$states)) {
    unweighted <- if (traits$gas) "gas()" else "hidden_markov_distrib()"
    stop_laplace(
      "invalid_value", paste0("`weights` cannot be used with `", unweighted, "`."), where = where, argument = "weights"
    )
  }
  check_outer_criterion(outer_criterion, model, traits, where)
  rule <- if (traits$path) sparse_criterion
  if (!is.null(rule)) check_rule(rule, model, where)

  by_cv <- !is.null(rule) && rule@name == "cv"
  data <- if (is.null(made)) model_data(model, data, where, weights = weights, by = if (by_cv) column_text(rule@values$by)) else made
  start <- check_start(start, data, where)
  # after every check, so that an error leaves the generator of R where it was
  if (is.null(seed) && (by_cv || traits$components)) {
    seed <- sample.int(n = .Machine$integer.max, size = 1L)
  }

  by_ml <- is_ml(outer_criterion)
  expected <- !is.null(outer_criterion) && outer_criterion@values$information@name == "expected_info"
  v <- control@values
  options <- members(
    format = 1,
    # with nothing to integrate, maximum likelihood needs no criterion
    method = if (traits$break_points) {
      if (!by_ml) "marginal_laplace"
    } else if (is.null(outer_criterion) || (by_ml && !traits$effects)) {
      "penalized_likelihood"
    },
    determinant_information = if (expected) "expected",
    inner_curvature = if (!is.null(v$inner_information)) {
      switch(
        v$inner_information@name,
        observed_info = "observed", expected_info = "expected", auto_info = "observed_else_expected"
      )
    },
    kink_correction = if (!is.null(v$cubic_correction)) if (v$cubic_correction) "cubic" else "none",
    kink_orthant_limit = v$orthant_limit,
    inner_tolerance = v$inner_tolerance,
    outer_tolerance = v$outer_tolerance,
    iteration_budget = v$max_iterations,
    restarts = v$restarts,
    inner_optimizer = describe_optimizer(v$inner_optimizer),
    outer_optimizer = describe_optimizer(v$outer_optimizer),
    least_distinct_values_per_segment = v$break_point_min_values,
    break_points = if (traits$break_points && !v$break_point_intervals) list(intervals = FALSE),
    selection = if (!is.null(rule)) describe_rule(rule, data$by),
    memory_limit = v$memory_limit,
    seed = seed,
    threads = threads
  )
  # an empty object, which `members()` would leave out, asks for the number of points that the library chooses
  if (has_points(outer_criterion)) {
    points <- outer_criterion@values$integral@values$points
    options[["integral"]] <- if (is.null(points)) stats::setNames(list(), character(0)) else list(points = points)
  }
  book <- new.env(parent = emptyenv())
  list(
    data = data,
    description = description_text(
      data$model, weights = data$weights, on_criterion = by_ml && traits$effects && !traits$break_points, book = book
    ),
    names = mget(
      c("equations", "tables", "holders", "terms", "effects", "smooths", "bends", "hyper_names", "read", "columns"), envir = book
    ),
    options = json_text(options),
    options_list = options,
    rule = rule,
    seed = seed,
    threads = if (is.null(threads)) 1L else threads,
    criterion = is.null(options$method),
    start = start,
    control = control
  )
}

# A fit saved by a version without the option has no `integral`.
has_points <- function(criterion) {
  !is.null(criterion) && !is.null(criterion@values$integral) && criterion@values$integral@name == "adaptive_quadrature"
}

# What a model has that decides how it is fitted. `effects`: coefficients with a law without a kink, which are integrated.
# `break_points`: some whose position has effects of a grouping; a position common to all the rows changes nothing here.
fit_traits <- function(m) {
  kinds <- character(0)
  effects <- FALSE
  break_points <- FALSE
  walk_model(
    m,
    on_equation = function(eq, paths) eq,
    on_term = function(tm, paths) {
      kinds <<- c(kinds, tm@kind)
      break_points <<- break_points || has_positions_of_groups(tm)
      effects <<- effects || tm@kind %in% c("s", "te", "random") || (tm@kind == "penalized" && !has_kink(tm, m))
      tm
    },
    on_block = function(b, paths) b
  )
  list(
    break_points = break_points,
    gas = "gas" %in% kinds,
    effects = effects,
    path = any(vapply(model_quantities(m), function(q) !is.null(q$tries), logical(1))),
    components = !is.null(components_of(m@distrib)),
    states = m@distrib@name == "hidden_markov"
  )
}

has_positions_of_groups <- function(tm) {
  if (tm@kind != "break_points") return(FALSE)
  parts <- tm@values$subformulas
  positions <- parts[startsWith(names(parts), "psi[")]
  any(vapply(positions, function(eq) any(vapply(eq@terms, function(t) t@kind == "random", TRUE)), TRUE))
}

positions_to_start <- function(m) {
  out <- NULL
  walk_model(m, function(eq, paths) eq, function(tm, paths) {
    psi <- if (tm@kind == "break_points") tm@values$psi
    if (!is.null(psi)) names(psi) <- sprintf("%s:psi[%d]:(Intercept)", paths[1L], seq_along(psi))
    out <<- c(out, psi)
    tm
  }, function(b, paths) b)
  out
}

has_kink <- function(tm, m) {
  v <- tm@values
  if (v$fn != "penalized") {
    return(v$fn != "ridge")
  }
  d <- if (is.null(v$block)) v$distrib else m@blocks[[v$block]]$distrib
  !is_vector_distrib(d) && d@name %in% names(kink_laws)
}

is_ml <- function(criterion) !is.null(criterion) && criterion@name == "ml"

check_outer_criterion <- function(criterion, m, traits, where) {
  refuse <- function(sentence, remedy) {
    stop_laplace("invalid_value", sentence, remedy, where = where, argument = "outer_criterion")
  }
  if (!is.null(criterion)) {
    return(invisible(NULL))
  }
  if (traits$break_points) {
    refuse("a model whose break-points have random effects needs an outer criterion.", "Use `outer_criterion = ml()` or `reml()`.")
  }
  free <- quantity_names(Filter(
    function(q) q$kind == "hyperparameter" && is.null(q$held) && is.null(q$tries), model_quantities(m)
  ))
  # the parameters of a law that have an equation
  add_equations <- function(v, path) free <<- c(free, paste0(path, ":", names(v$subformulas), recycle0 = TRUE))
  walk_model(
    m,
    on_equation = function(eq, paths) eq,
    on_term = function(tm, paths) {
      if (tm@kind %in% c("s", "te", "random", "penalized")) add_equations(tm@values, paths[1L])
      tm
    },
    on_block = function(b, paths) {
      add_equations(b, paths[1L])
      b
    }
  )
  if (length(free) > 0L) {
    refuse(
      paste0("`", free[1L], "` is not held, and `outer_criterion = NULL` does not estimate it."),
      "Hold it in `fixed` of `laplace_model()`, or use `outer_criterion = ml()`."
    )
  }
}

check_rule <- function(rule, m, where) {
  refuse <- function(sentence) stop_laplace("not_available", sentence, where = where, argument = "sparse_criterion")
  if (!is.null(rule@values$k) && rule@values$k != 2) {
    refuse("`k` of `aic()` can only be 2 in this version.")
  }
  if (rule@name != "cv" && has_group_path(m)) {
    stop_laplace(
      "not_available", paste0("`", rule@name, "()` cannot choose the `sigma` of `group_lasso()` in this version."),
      "Write `sparse_criterion = cv(nfolds = 10)`.", where, "sparse_criterion"
    )
  }
}

# Whether the strength of a group_lasso() is chosen on a path.
has_group_path <- function(m) {
  found <- any(vapply(m@blocks, function(b) b$kind == "group_lasso" && length(b$path) > 0L, TRUE))
  walk_model(m, function(eq, paths) eq, function(tm, paths) {
    found <<- found || (tm@kind == "penalized" && tm@values$fn == "group_lasso" && length(tm@values$path) > 0L)
    tm
  }, function(b, paths) b)
  found
}

describe_rule <- function(rule, by) {
  if (rule@name == "cv") {
    members(kind = "cross_validation", folds = rule@values$nfolds, by = by)
  } else {
    members(kind = "information_criterion", criterion = paste0("conditional_", rule@name), observations = rule@values$observations)
  }
}

# The starting values, with the names of the coefficients and of the hyperparameters that they are for: those of `start`
# and the positions given as `psi` in `seg()`, `jump()` and `jseg()`.
check_start <- function(start, made, where, argument = "start") {
  word <- if (argument == "start") "starting value" else "value"
  if (!is.null(start)) start <- check_values(start, argument, where)
  start <- c(start, positions_to_start(made$model))
  if (is.null(start)) {
    return(NULL)
  }
  refuse <- function(code, ...) stop_laplace(code, paste0(...), where = where, argument = argument)
  quantities <- quantities_with_data(made)
  fixed <- without_spaces(names(made$model@fixed))
  out <- double(0)
  for (nm in names(start)) {
    for (q in find_quantities(nm, quantities, made$model, where, argument)) {
      if (q$kind %in% c("equation", "term")) {
        refuse("invalid_value", "`", q$name, "` is ", kind_text(q), " and has no single ", word, ". Name one of its coefficients, as `coefficient_names()` lists them.")
      }
      if (!is.null(q$held) || any(c(without_spaces(q$name), q$aliases) %in% fixed)) {
        refuse("conflict", "`", q$name, "` is held and takes no ", word, ".")
      }
      if (isTRUE(q$left_out)) {
        refuse("conflict", "`", q$name, "` is not estimated: its column is a linear combination of the columns before it.")
      }
      if (q$kind == "hyperparameter") {
        check_domain(q$name, start[[nm]], q$domain$lower, q$domain$upper, where)
      }
      if (q$name %in% names(out)) {
        refuse("conflict", "`", q$name, "` is given twice in `", argument, "`.")
      }
      out[[q$name]] <- start[[nm]]
    }
  }
  out
}
