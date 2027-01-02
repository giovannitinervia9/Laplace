# What a fitted model says. Each function asks the library, which has the fitted model, and gives its answer the names of R.

# Asks one question of a fitted model. `...` are the members of the request, and `data` what model_data() makes, for the
# questions that read rows.
ask_fit <- function(f, question, ..., data = NULL, where = NULL) {
  ask_fits(list(f), question, ..., data = data, where = where)
}

# A question to one fit or more.
ask_fits <- function(fits, question, ..., data = NULL, where = NULL) {
  need_library()
  ask <- function() .Call(
    C_query_fits, lapply(fits, function(f) f@handle$fitted), json_text(c(list(format = 1, ask = question), members(...))),
    if (!is.null(data)) lapply(data$columns, stored_as_double),
    if (!is.null(data)) lapply(data$matrices, stored_as_double), function(state) 0L
  )
  answer <- ask()
  if (is.null(answer)) {
    # a fit that was saved, or sent to another process, is its bytes until the first question
    start_library()
    for (f in fits) if (is.raw(f@handle$fitted)) f@handle$fitted <- from_library(.Call(C_read_fit, f@handle$fitted), where)
    answer <- ask()
  }
  if (identical(answer, FALSE)) interrupt()
  from_library(answer, where)
}

# The coefficients of a fit, in the order of the model: `name`, `estimate`, `se`, `role`, `state`, `held_because`, and
# `owner`, the path of the term of a smooth, of an effect or of a penalized coefficient, or "" in a linear part. One left
# out because it is a combination of others has no estimate and the state `left_out`. Those of the equations of
# hyperparameters are marked in `of_hyper`: the library has them among the hyperparameters.
coefficient_rows <- function(f, covariance = NULL) {
  table <- ask_fit(f, "coefficients", covariance = covariance)$coefficients
  out <- data.frame(
    name = coefficient_paths(table, f@names), estimate = table$estimate, se = table$standard_error, role = table$role,
    state = table$state, held_because = table$held_because, term = table$term
  )
  of_term <- !(paste0(f@names$terms[term_key(table$equation, table$term)]) == "NA")
  effect <- !nzchar(table$equation) & !(table$term %in% names(f@names$columns))
  out$owner <- ifelse(of_term, f@names$terms[term_key(table$equation, table$term)], "")
  out$of_hyper <- FALSE
  if (any(effect)) out$owner[effect] <- owners_of_effects(out$name[effect], f)
  out <- rbind(out, equation_coefficients(f))
  quantities <- quantities_with_data(f@data)
  shared <- shared_seconds(f@data$model)
  by_owner <- split(seq_len(nrow(out)), factor(out$owner, levels = unique(out$owner)))
  by_name <- match(quantity_names(quantities), out$name)
  used <- lapply(seq_along(quantities), function(i) {
    q <- quantities[[i]]
    if (q$kind == "coefficient") {
      if (isTRUE(q$left_out)) return(0L)
      if (!is.na(by_name[i])) return(by_name[i])
      if (!any(q$name == shared | startsWith(q$name, paste0(shared, ":")))) {
        stop_laplace("internal_error", paste0("the library did not give the coefficient `", q$name, "`. Please report it."))
      }
      return(NULL)
    }
    if (q$kind == "term") by_owner[[q$name]]
  })
  left <- vapply(used, identical, TRUE, 0L)
  order <- unlist(used)
  rest <- setdiff(seq_len(nrow(out)), order)
  is_start <- grepl(":init:|^init\\[", out$name[rest])
  # what the distrib or the response holds, such as the exponent of box_cox_response(), is no quantity of the formulas
  unknown <- rest[!is_start & out$state[rest] != "held"]
  start_of_recursion <- rest[is_start]
  if (length(unknown) > 0L) no_name("the coefficient `", out$name[unknown[1L]], "`")
  rows <- out[ifelse(order == 0L, NA_integer_, order), ]
  rows$name[order == 0L] <- quantity_names(quantities)[left]
  rows$state[order == 0L] <- "left_out"
  rows$owner[order == 0L] <- ""
  rows <- rbind(rows, out[start_of_recursion, ])
  rownames(rows) <- NULL
  rows
}

# The coefficients of the equations of hyperparameters, as rows of coefficient_rows().
equation_coefficients <- function(f) {
  t <- ask_fit(f, "hyperparameters")$hyperparameters
  paths <- hyperparameter_paths(t, f@names)
  t <- t[paths$coefficient, ]
  if (nrow(t) == 0L) return(NULL)
  state <- t$state
  state[state == "infinite"] <- ifelse(t$estimate[state == "infinite"] > 0, "to_plus_infinity", "to_minus_infinity")
  data.frame(
    name = paths$path[paths$coefficient], estimate = t$estimate, se = t$standard_error,
    role = ifelse(state == "held", "held", "on_criterion"), state = state, held_because = "", term = t$of_term, owner = "", of_hyper = TRUE
  )
}

# The quantities that are another one: coefficients, whole terms, whole equations.
shared_seconds <- function(m) {
  out <- character(0)
  walk_model(m, function(eq, paths) {
    out <<- c(out, sprintf("%s:%s", paths[1L], names(eq@equal)), if (length(eq@same_as) > 0L) paths[1L])
    eq
  }, function(tm, paths) {
    if (!is.null(tm@values$same_as)) out <<- c(out, paths[1L])
    tm
  }, function(b, paths) b)
  out
}

# The term of each effect of a block, from its path.
owners_of_effects <- function(names, f) {
  owners <- character(0)
  walk_model(f@data$model, function(eq, paths) eq, function(tm, paths) {
    if (tm@kind == "random") owners <<- c(owners, paths[1L])
    tm
  }, function(b, paths) b)
  out <- rep("", length(names))
  for (owner in owners[order(nchar(owners))]) {
    out[startsWith(names, paste0(owner, ":"))] <- owner
  }
  out
}

is_smooth_or_effect <- function(rows, f) {
  rows$owner %in% names(f@names$smooths) | rows$owner %in% names(Filter(length, f@names$effects)) |
    grepl(":random(", rows$owner, fixed = TRUE)
}

#' Extract coefficients of a model fit
#'
#' Gives the estimated coefficients of a model fitted by \code{\link{laplace}}.
#'
#' Coefficient names follow \code{\link{coefficient_names}}.
#' A coefficient whose column is a linear combination of earlier columns is left out of the fit and has estimate `NA`.
#' A coefficient that is shared across parameters appears once under its first name.
#' Coefficients of penalized terms, such as `mu:lasso(X):X1`, are included by default.
#' Coefficients of the equations of hyperparameters (smoothing parameters, standard deviations of random effects, and
#' other penalty parameters), such as `mu:random(1 | id):sigma:treated`, are also included by default.
#' With `all = TRUE`, the returned vector also includes smooth basis coefficients, such as `mu:s(age):unpenalized[1]`
#' for the unpenalized part and `mu:s(age):basis[1]` for the others.
#' With `all = TRUE`, it also includes random effects of groups, such as `mu:random(1 | id):(Intercept)[a]` for level
#' `a`.
#'
#' @section Usage:
#' ```r
#' coef(object, ..., all = FALSE)
#' ```
#'
#' @param object A model fitted by \code{\link{laplace}}.
#' @param ... Additional arguments, which are not used. An argument here is an error.
#' @param all If `TRUE`, smooth basis coefficients and random effects of groups are included. If `FALSE`, they are omitted.
#'
#' @return A named numeric vector of coefficient estimates.
#' @seealso \code{\link{vcov.laplace_fit}}, \code{\link{summary.laplace_fit}}, \code{\link{random_effects}},
#'   \code{\link{coefficient_names}}, \code{\link{laplace}}
#' @examples
#' \dontrun{
#' m <- laplace_model(
#'   response = weight,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 1 + Time + random(1 | Chick))
#' )
#' f <- laplace(model = m, data = ChickWeight)
#' coef(object = f)
#' coef(object = f, all = TRUE)
#' }
#' @name coef.laplace_fit
#' @importFrom stats coef
NULL

S7::method(coef, fit_class) <- function(object, ..., all = FALSE) {
  refuse_dots("coef()", ...)
  rows <- coefficient_rows(object)
  if (!check_flag(all, "all", "`coef()`")) rows <- rows[!is_smooth_or_effect(rows, object), ]
  stats::setNames(rows$estimate, rows$name)
}

#' Number of observations in a model fit
#'
#' Gives the number of data rows that a model fitted by \code{\link{laplace}} used.
#'
#' @section Usage:
#' ```r
#' nobs(object, ...)
#' ```
#'
#' @param object A model fitted by \code{\link{laplace}}.
#' @param ... Additional arguments, which are not used. An argument here is an error.
#'
#' @return The number of rows that the fit used (an integer).
#' @seealso \code{\link{coef.laplace_fit}}, \code{\link{formula.laplace_fit}}, \code{\link{logLik.laplace_fit}},
#'   \code{\link{laplace}}
#' @examples
#' \dontrun{
#' m <- laplace_model(
#'   response = weight,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 1 + Time + random(1 | Chick))
#' )
#' f <- laplace(model = m, data = ChickWeight)
#' nobs(object = f)
#' }
#' @name nobs.laplace_fit
#' @importFrom stats nobs
S7::method(nobs, fit_class) <- function(object, ...) {
  refuse_dots("nobs()", ...)
  nrow(ask_fit(object, "plan", where = "`nobs()`")$rows)
}

#' Formulas of a fitted model
#'
#' Gives the list of model formulas that were passed to \code{\link{laplace_model}} for a fitted model.
#'
#' @section Usage:
#' ```r
#' formula(x, ...)
#' ```
#'
#' @param x A model fitted by \code{\link{laplace}}.
#' @param ... Additional arguments, which are not used. An argument here is an error.
#'
#' @return A list of two-sided formulas, one for each modeled parameter.
#' @seealso \code{\link{laplace_model}}, \code{\link{update.laplace_fit}}, \code{\link{coef.laplace_fit}},
#'   \code{\link{nobs.laplace_fit}}
#' @examples
#' \dontrun{
#' m <- laplace_model(
#'   response = weight,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 1 + Time + random(1 | Chick))
#' )
#' f <- laplace(model = m, data = ChickWeight)
#' formula(x = f)
#' }
#' @name formula.laplace_fit
#' @importFrom stats formula
S7::method(formula, fit_class) <- function(x, ...) {
  refuse_dots("formula()", ...)
  x@model@formula
}

#' Fit a model again with updated arguments
#'
#' Repeats the call to \code{\link{laplace}} that produced a fitted model, replacing any arguments that are given in `...`.
#'
#' Arguments that are not replaced are evaluated again in the calling environment, so `data` is read as it exists now.
#' The search starts from automatic starting values unless `start` is given.
#' To change an equation, update the model object with \code{\link{update.laplace_model}} and pass it as `model`.
#'
#' @section Usage:
#' ```r
#' update(object, ...)
#' ```
#'
#' @param object A model fitted by \code{\link{laplace}}.
#' @param ... Named arguments of \code{\link{laplace}} that replace those stored in `object`. Unnamed arguments and unknown
#'   argument names are refused.
#'
#' @return A model of class `laplace_marginal_fit` returned by \code{\link{laplace}}.
#' @seealso \code{\link{laplace}}, \code{\link{update.laplace_model}}, \code{\link{laplace_model}},
#'   \code{\link{formula.laplace_fit}}, \code{\link{convergence}}
#' @examples
#' \dontrun{
#' m <- laplace_model(
#'   response = weight,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 1 + Time + random(1 | Chick))
#' )
#' f <- laplace(model = m, data = ChickWeight)
#' update(object = f, outer_criterion = reml())
#' m2 <- update(object = m, formula = list(sigma ~ 1 + Time))
#' update(object = f, model = m2)
#' }
#' @name update.laplace_fit
S7::method(update, fit_class) <- function(object, ...) {
  written <- as.list(substitute(list(...)))[-1L]
  if (length(written) > 0L && (is.null(names(written)) || !all(nzchar(names(written))))) {
    stop_laplace("invalid_value", "every argument needs its name.", "Write `update(f, data = other)`.", "`update()`")
  }
  refuse_unknown_arguments(names(written), names(formals(laplace)), "update")
  call <- match.call(laplace, object@call)
  call[names(written)] <- written
  eval(call, parent.frame())
}

refuse_dots <- function(fn, ...) {
  if (...length() > 0L) {
    nm <- ...names()[1L]
    stop_laplace(
      "unknown_argument",
      if (length(nm) && nzchar(nm)) paste0("there is no argument `", nm, "`.") else "an argument without a name is not used by this function.",
      where = paste0("`", fn, "`")
    )
  }
}

# ---------------------------------------------------------------- how the search ended

#' Check whether a model fit converged
#'
#' Reports whether the optimization of a model fitted by \code{\link{laplace}} reached a minimum.
#'
#' The slot `@state` of the returned object is one of four values:
#' - `"converged"`: the searches ended, and the second derivatives at the estimates confirm a minimum. A coefficient can
#'   still go to infinity, which the column `state` of \code{\link{summary.laplace_fit}} says.
#' - `"boundary"`: as `"converged"`, except that at least one estimate lies at the end of its domain (such as a standard
#'   deviation of `0`) or, in a mixture or hidden Markov model, the expected number of rows (or groups) in a
#'   component, or the expected number of moves between two states, is below `0.05`.
#' - `"not_converged"`: the search stopped before reaching a minimum (or `progress` stopped it), so the estimates come
#'   from the last accepted point and have no standard errors; in a mixture or hidden Markov model, this also occurs when
#'   a continuous component collapses onto one value.
#' - `"unknown"`: the search ended, but the second derivatives do not confirm a minimum, or the data and the penalties
#'   do not determine some coefficients.
#'
#' The slot `@reason` describes the outcome in words.
#' The slot `@searches` has one row for the search over the coefficients and, when there is one, a row for the search
#' over the hyperparameters and any unpenalized coefficients estimated together with them.
#'
#' Printing shows whether the fit converged and a table with one row for each search, `marginal likelihood` and
#' `coefficients`. Its columns are `steps`, empty when the search started at the estimates; `gain left`, the increase of the
#' log-likelihood expected from another step; `limit`, the tolerance below which that gain ends the search; and `maximum`,
#' which says whether the second derivatives confirm a maximum. A second table, when there is something to say, has the rows
#' of `@estimates`. Of the events only those that change how the estimates are read are printed.
#'
#' @param object A model fitted by \code{\link{laplace}}.
#'
#' @return A convergence result of class `laplace_convergence` with slots:
#'   `@state` (one of the four strings above); `@reason` (text
#'   explanation); `@stopped` (`TRUE` if `progress` stopped the fit); `@seconds` (elapsed fitting time); `@starts` (number
#'   of starting points tried); `@searches` (data frame with `search`, `status`, `value`, `decrement`, `tolerance`,
#'   `iterations`, and evaluation counts); `@curvatures` (data frame that says whether each matrix
#'   of second derivatives is positive definite); `@boundary` (data frame of parameters at a domain boundary or mixture
#'   components to which almost no row belongs); `@at_kink` (character vector of coefficients, or sums of coefficients, that a sparse penalty
#'   sets to 0); `@events` (data frame of the events of the fit, such as an integral that was approximated or a
#'   chosen rate at the end of its candidate values); `@code` (a short name of the outcome); `@estimates` (data frame
#'   with `name`, `estimate`, and `state` of the estimates that are at the end of their domain, go to infinity, or are not
#'   determined by the data, of the correlation matrices that are singular, and of the components or states without rows); and
#'   `@integral` (with \code{\link{adaptive_quadrature}}, data frame with `points`, the larger number `check_points`, and
#'   `log_likelihood_change`, the change of the log-likelihood with them; otherwise `NULL`).
#' @seealso \code{\link{laplace}}, \code{\link{laplace_control}}, \code{\link{summary.laplace_fit}},
#'   \code{\link{vcov.laplace_fit}}
#' @examples
#' \dontrun{
#' m <- laplace_model(
#'   response = weight,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 1 + Time + random(1 | Chick))
#' )
#' f <- laplace(model = m, data = ChickWeight)
#' convergence(object = f)
#' }
#' @export
convergence <- function(object) {
  exact_arguments("convergence")
  where <- "`convergence()`"
  check_required(missing(object), "object", where)
  check_object(object, fit_class, "object", where, "laplace()")
  t <- ask_fit(object, "certificate", where = where)
  value <- function(name) value_of_row(t$summary, name)
  reason <- name_singular_matrices(names_of_model(value("reason"), object, where), object, where)
  stopped <- value("stopped_by_request") == 1
  code <- as.character(value("reason_code"))
  convergence_class(
    state = value("state"),
    reason = if (stopped) "The function given in `progress` stopped it." else reason,
    stopped = stopped, seconds = value("elapsed_seconds"), starts = value("starts_tried"), searches = t$searches,
    curvatures = t$curvatures, boundary = t$boundary, at_kink = t$at_kink$coefficient, events = events_of(t$events, object, where),
    code = code, estimates = estimates_to_look_at(object, t$boundary, if (code %in% "estimates_not_determined") reason),
    integral = if (!is.null(t$integral)) as.data.frame(as.list(stats::setNames(t$integral$number, t$integral$name)))
  )
}

# The estimates that are no ordinary maximum: `name`, `estimate`, `state`. `not_determined` is the sentence that names the
# coefficients that the data do not determine.
estimates_to_look_at <- function(f, boundary, not_determined = NULL) {
  rows <- function(name, estimate, state) {
    data.frame(name = name, estimate = as.numeric(estimate), state = rep_len(state, length(name)))
  }
  of <- coefficient_rows(f)
  hyper <- fitted_hyperparameters(f)
  far <- of$state %in% c("to_plus_infinity", "to_minus_infinity")
  out <- rows(of$name[far], of$estimate[far], ifelse(of$state[far] == "to_plus_infinity", "to infinity", "to -infinity"))
  own <- of$state == "boundary"
  end <- hyper$state %in% c("boundary", "infinite")
  # a matrix has one row, and not one for each of its correlations
  own_table <- ask_fit(f, "hyperparameters")$hyperparameters
  paths <- hyperparameter_paths(own_table, f@names)
  entry <- paths$pair | paths$covariance
  matrix <- unique(sub("^(.*:(cor|covariance))\\[.*$", "\\1", paths$path[entry & own_table$state == "boundary"]))
  one <- end & !(hyper$name %in% paths$path[entry])
  out <- rbind(
    rows(of$name[own], of$estimate[own], "boundary"), rows(hyper$name[one], hyper$estimate[one], "boundary"),
    rows(matrix, rep(NA, length(matrix)), "singular matrix"), out
  )
  if (length(not_determined) > 0L) {
    said <- gsub("`", "", regmatches(not_determined, gregexpr("`[^`]+`", not_determined))[[1L]], fixed = TRUE)
    more <- regmatches(not_determined, regexpr("and [0-9]+ more", not_determined))
    known <- c(stats::setNames(of$estimate, of$name), stats::setNames(hyper$estimate, hyper$name))
    out <- rbind(out, rows(c(said, more), known[c(said, more)], "not determined"))
  }
  # a break-point at the last place that it may reach
  place <- boundary[boundary$name %in% "position", ]
  place$owner <- gsub("`", "", vapply(place$owner, names_of_model, "", f = f, where = "`convergence()`"), fixed = TRUE)
  out <- rbind(out, rows(place$owner, place$value, "end of its range"))
  # a component of a mixture, a hidden state, a move between two states
  closed <- boundary[boundary$name %in% c("expected_units", "spread", "probability"), ]
  is <- c(expected_units = "almost no row", spread = "closed on one value", probability = "never happens")
  rbind(out, rows(closed$owner, ifelse(closed$name == "probability", closed$value, NA), unname(is[closed$name])))
}

events_of <- function(events, f, where) {
  events <- events_in_words(events)
  events$text <- names_of_model(events$text, f, where)
  events
}

# The sentence of the library with the names of the model: `mu:random(1 | id):sigma`.
names_of_model <- function(sentence, f, where) {
  # coefficients listed as `equation, term, label`
  if (any(grepl("do not determine", sentence, fixed = TRUE))) {
    known <- ask_fit(f, "coefficients", where = where)$coefficients
    said <- paste0(ifelse(nzchar(known$equation), paste0(known$equation, ", "), ""), known$term, ", ", known$label)
    path <- coefficient_paths(known, f@names)
    for (i in order(-nchar(said))) sentence <- gsub(said[i], paste0("`", path[i], "`"), sentence, fixed = TRUE)
  }
  sentence <- plain_words(sentence)
  sentence <- name_equations_at_end(sentence, f)
  if (!any(grepl("equation of `|, `|, [a-z]+`", sentence))) return(sentence)
  hyper <- ask_fit(f, "hyperparameters", where = where)$hyperparameters
  path <- hyperparameter_paths(hyper, f@names)$path
  name <- paste0(ifelse(nzchar(hyper$part), paste0(hyper$part, ", "), ""), hyper$name)
  for (i in order(-nchar(name))) {
    for (said in c(sprintf("equation of `%s`, term `%s`, `%s`", hyper$equation[i], hyper$term[i], name[i]),
                   sprintf("`%s, %s, %s`", hyper$equation[i], hyper$term[i], name[i]),
                   if (!nzchar(hyper$equation[i])) sprintf("`%s`, `%s`", hyper$term[i], name[i]))) {
      sentence <- gsub(said, paste0("`", path[i], "`"), sentence, fixed = TRUE)
    }
  }
  sentence
}

# "`mu:random(1 | g)`, `sigma for the levels `1`, `2` and 5 others`" of the library, the levels where a hyperparameter with an
# equation is at the end of its domain, as "`mu:random(1 | g):sigma` for the levels `1`, `2` and 5 others".
name_equations_at_end <- function(sentence, f) {
  for (owner in names(f@names$hyper_names)) {
    known <- f@names$hyper_names[[owner]]
    bare <- if (sum(known$equation) == 1L) sub("^.*\\.", "", known$library) else known$library
    # with one coordinate the library writes `sd[1]` for `sd`
    alone <- paste0(known$library, "[1]")
    for (i in which(known$equation)) {
      for (nm in unique(c(known$library[i], bare[i], alone[i]))) {
        said <- paste0("`\\Q", owner, "\\E`, `\\Q", nm, "\\E`? for (every level|the levels? `[^`]*`(?:, `[^`]*`)*(?: and [0-9]+ others)?)`?")
        sentence <- gsub(said, paste0("`", gsub("\\", "\\\\", known$path[i], fixed = TRUE), "` for \\1"), sentence, perl = TRUE)
      }
    }
  }
  sentence
}

# The library estimates the correlations of three columns or more through other numbers: when one of these is at the end of its
# domain the matrix is singular, and the sentence names the matrix.
name_singular_matrices <- function(sentence, f, where) {
  hyper <- ask_fit(f, "hyperparameters", where = where)$hyperparameters
  paths <- hyperparameter_paths(hyper, f@names)
  # the correlations of an effect that goes to 0 are 0, and the matrix is not singular
  ends <- unique(paths$path[paths$pair & hyper$state == "boundary" & hyper$estimate != 0])
  for (owner in unique(sub(":cor\\[.*$", "", ends))) {
    matrix <- paste0("correlation matrix of `", owner, "`")
    for (nm in ends[startsWith(ends, paste0(owner, ":cor["))]) sentence <- sub(paste0("`", nm, "`"), matrix, sentence, fixed = TRUE)
    while (any(twice <- vapply(c(", ", "; "), function(s) grepl(paste0(matrix, s, matrix), sentence, fixed = TRUE), TRUE))) {
      sentence <- sub(paste0(matrix, names(which(twice))[1L], matrix), matrix, sentence, fixed = TRUE)
    }
  }
  sentence
}

state_words <- c(
  converged = "yes", boundary = "yes", not_converged = "no", unknown = "not known"
)

# Why a fit is not said to have converged, by the code of the library, and how a search stopped, by its status.
code_words <- c(
  value_not_finite = "the likelihood is not finite at the estimates", decrement_not_computed = "gain left not computed",
  coefficient_curvature_not_positive_definite = "no maximum at the estimates",
  criterion_curvature_not_positive_definite = "no maximum at the estimates",
  criterion_curvature_not_computed = "maximum not checked", estimates_not_determined = "coefficients not determined",
  component_unbounded = "a component closed on one value", stopped_by_request = "stopped by `progress`"
)
status_words <- c(
  iteration_budget = "`max_iterations` reached", evaluation_budget = "limit of evaluations reached", stalled = "search stalled",
  line_search_failed = "search stalled", start_not_admissible = "no likelihood at the starting values"
)

# The events that change how the estimates are read. The others say how the search went, and stay in `@events`.
useful_events <- c(
  "points_left_out",
  "few_effective_points", "too_few_points", "standard_errors_depend_on_points", "restricted_likelihood_inexact",
  "restricted_likelihood_not_computed", "strongest_candidate", "weakest_candidate", "flat_start", "thresholds_meet"
)

# After "converged: no" and "converged: not known": some words, or NULL when the library has only a sentence.
stop_words <- function(x) {
  if (x@stopped) return(code_words[["stopped_by_request"]])
  if (x@code %in% names(code_words)) return(code_words[[x@code]])
  status <- intersect(x@searches$status, names(status_words))
  if (x@code %in% c("criterion_search_not_converged", "coefficient_search_not_converged") && length(status) > 0L) status_words[[status[1L]]]
}

# Columns with their names above: the first on the left, the others on the right.
text_table <- function(cells) {
  first <- c("", cells[[1L]])
  others <- Map(function(name, text) format(c(name, text), justify = "right"), names(cells)[-1L], cells[-1L])
  sub(" +$", "", do.call(paste, c(list(paste0("  ", format(first))), unname(others), sep = "  ")))
}

# "converged: no, search stalled", or the sentence of the library below when there are no words for it.
state_lines <- function(x) {
  fine <- x@state %in% c("converged", "boundary")
  why <- if (!fine) stop_words(x)
  c(
    paste(c(paste0("converged: ", state_words[[x@state]]), why), collapse = ", "),
    if (!fine && is.null(why)) strwrap(x@reason, width = 80L, indent = 2L, exdent = 2L)
  )
}

S7::method(print, convergence_class) <- function(x, ...) {
  lines <- state_lines(x)
  s <- x@searches
  short <- function(v) ifelse(is.na(v), "", vapply(v, format, "", digits = 2L))
  # a penalty that sets coefficients to 0 has no second derivatives to look at
  at <- match(s$search, if (!identical(x@code, "converged_with_kinks")) x@curvatures$matrix)
  lines <- c(lines, "", text_table(list(
    name = ifelse(s$search == "criterion", "marginal likelihood", "coefficients"),
    # 0 when the search started at the estimates
    steps = ifelse(s$iterations > 0 | is.na(s$decrement), format(s$iterations, trim = TRUE), ""),
    `gain left` = short(s$decrement), limit = short(s$tolerance),
    maximum = ifelse(is.na(at), "", ifelse(x@curvatures$positive_definite[at] == 1, "yes", "no"))
  )))
  e <- x@estimates
  if (nrow(e) > 0L) {
    number <- decimals(e$estimate, 4L)
    number[is.na(e$estimate)] <- ""
    lines <- c(lines, "", text_table(list(name = e$name, estimate = number, state = e$state)))
  }
  if (!is.null(x@integral)) {
    change <- stats::setNames(list(short(x@integral$log_likelihood_change)), paste("change with", x@integral$check_points, "points"))
    lines <- c(lines, "", text_table(c(list(name = "integral of the random effects", points = as.character(x@integral$points)), change)))
  }
  notes <- x@events$text[x@events$name %in% useful_events]
  if (length(notes) > 0L) lines <- c(lines, "", unlist(lapply(notes, strwrap, width = 80L, exdent = 2L)))
  cat(c(lines, "", if (x@starts > 1) paste("starts tried:", x@starts), paste("elapsed time:", seconds_text(x@seconds))), sep = "\n")
  invisible(x)
}

# ---------------------------------------------------------------- print

# The numbers of a print, by name.
fit_values <- function(f, covariance = NULL) {
  rows <- coefficient_rows(f, covariance)
  hyper <- fitted_hyperparameters(f)
  list(
    coefficients = rows, at = stats::setNames(seq_len(nrow(rows)), rows$name),
    of = split(seq_len(nrow(rows)), rows$owner), hyper = hyper, whole = whole_blocks(f@data$model),
    fit = f, ordinal = f@data$model@distrib@name == "ordinal"
  )
}

# The hyperparameters of a fit, each correlation as that of its pair.
fitted_hyperparameters <- function(f) {
  t <- ask_fit(f, "hyperparameters")$hyperparameters
  hyperparameter_rows(with_matrix_entries(t, hyperparameter_paths(t, f@names), f), f@names)
}

# The same for the entries of a covariance matrix, on the rows `paths$covariance`: the free scale of a variance is its
# logarithm.
with_matrix_entries <- function(table, paths, f) {
  table <- with_correlations(table, paths$pair, f)
  p <- paths$partial
  table$estimate[p] <- tanh(table$free_estimate[p])
  table$standard_error[p] <- table$free_standard_error[p] * (1 - table$estimate[p]^2)
  if (!any(paths$covariance)) return(table)
  t <- tryCatch(ask_fit(f, "criterion_covariance"), laplace_error = function(e) NULL)
  key <- function(x) paste(x$equation, x$term, sep = "\r")
  for (owner in unique(key(table)[paths$covariance])) {
    to <- which(paths$covariance & key(table) == owner)
    to <- to[order(as.integer(gsub("[^0-9]", "", table$name[to])))]
    at <- match(paste(owner, table$name[to], sep = "\r"), paste(key(t$names), t$names$name, sep = "\r"))
    v <- if (!is.null(t)) as.matrix(t$values)[at, at, drop = FALSE] else matrix(NA_real_, length(to), length(to))
    entries <- cholesky_entries(table$free_estimate[to], function(p, q) v[p, q])
    x <- vapply(entries, function(e) e$value, 0)
    se <- vapply(entries, function(e) e$se, 0)
    variance <- !grepl(", ", sub("^.*:covariance\\[", "", paths$path[to]), fixed = TRUE)
    table$estimate[to] <- x
    table$standard_error[to] <- se
    table$free_estimate[to] <- ifelse(variance, log(abs(x)), x)
    table$free_standard_error[to] <- ifelse(variance, se / x, se)
  }
  table
}

# The library estimates the correlations of three columns or more through other numbers: here the correlations of the
# pairs, which it has too, take their place in the table, on the rows `pair`. The free scale is that of the rhobit.
with_correlations <- function(table, pair, f) {
  if (!any(pair)) return(table)
  t <- ask_fit(f, "correlations")$correlations
  key <- function(x) paste(x$equation, x$term, x$part, sep = "\r")
  for (owner in unique(key(table)[pair])) {
    to <- which(pair & key(table) == owner)
    number <- as.integer(gsub("[^0-9]", "", table$name[to]))
    path <- hyperparameter_paths(table[to, ], f@names)$path
    lags <- grepl(":cor\\[lag [0-9]+\\]$", path)
    of <- t[key(t) == owner, ]
    pairs <- effect_pairs(sub(":cor\\[.*$", "", path[1L]), f@names)
    own <- match(path, pairs$path[match(paste0("correlation(", of$first, ", ", of$second, ")"), pairs$library)])
    # the distance `k` is that of the first column and of the column `k + 1`
    of <- of[ifelse(lags, choose(number, 2) + 1, own), ]
    # a pair with the first column has a number of its own, whose standard error exists also at an end of the others
    own <- is.na(of$standard_error) & of$first == of$first[1L] & (!lags | number == 1L)
    slope <- 1 - of$estimate^2
    of$standard_error[own] <- (table$free_standard_error[to] * slope)[own]
    table$estimate[to] <- of$estimate
    table$standard_error[to] <- of$standard_error
    table$free_estimate[to] <- atanh(of$estimate)
    table$free_standard_error[to] <- of$standard_error / slope
  }
  table
}

short_number <- function(x) vapply(x, format, "", digits = 3L)

# convergence() names the estimates at the end of their domain.
said_of_state <- function(state) ifelse(state == "held", " (held)", "")

# The numbers of a law of effects that a print has, without those of `out`: a free covariance matrix is by the rows of
# with_sd_and_cor().
printed_hyper <- function(v, path, values, out) {
  written <- setdiff(names(v$params), out)
  known <- substring(values$hyper$name, nchar(path) + 2L)[startsWith(values$hyper$name, paste0(path, ":"))]
  # `cor[b, c | a]` and `covariance[a] (Cholesky scale)`, in a matrix where another number has an equation
  written <- vapply(written, function(nm) {
    other <- known[startsWith(known, paste0(nm, " (")) | startsWith(known, sub("]$", " | ", nm))]
    if (nm %in% known || length(other) == 0L) nm else other[1L]
  }, "", USE.NAMES = FALSE)
  entry <- startsWith(written, "covariance") & !endsWith(written, " (Cholesky scale)")
  inverse <- which(startsWith(written, "precision_correlation"))
  pairs <- known[startsWith(known, "cor[")]
  if (length(inverse) > 0L && length(pairs) > 0L) return(append(written[-inverse], pairs, after = inverse[1L] - 1L))
  if (!any(entry)) return(written)
  of <- function(kind) grep(paste0(path, ":", kind, "["), values$hyper$name, fixed = TRUE)
  c(substring(values$hyper$name[c(of("sd"), of("cor"))], nchar(path) + 2L), written[!entry])
}

# Of a Student t the rows `sd` of with_sd_and_cor() are `scale`.
printed_name <- function(names, v) {
  if (!("covariance" %in% without_index(names(v$params)))) return(names)
  sub("^sd(?=\\[|$)", scale_name(v$distrib@links), names, perl = TRUE)
}

# `sigma 0.41, lambda 3.1`: the numbers of the law of a term or of a block, below `path`.
hyper_text <- function(v, path, values, nms = printed_hyper(v, path, values, names(v$subformulas)), as = stats::setNames(nms, nms)) {
  text <- vapply(nms, function(nm) {
    if (!is.null(v$equal[[nm]])) return(paste0(as[[nm]], " = ", v$equal[[nm]]))
    i <- match(paste0(path, ":", nm), values$hyper$name)
    if (is.na(i)) return("")
    paste0(printed_name(as[[nm]], v), " ", short_number(values$hyper$estimate[i]), said_of_state(values$hyper$state[i]))
  }, "")
  text[nzchar(text)]
}

# The lines of a print are rows of `indent`, `left` and either `number` or `text`. summary() puts numbers in columns: `at` is
# the row of the table `from`, "coefficients" or "hyper", that has them.
print_row <- function(indent, left, number = NA_real_, text = NA_character_, at = NA_integer_, from = NA_character_) {
  data.frame(indent = indent, left = left, number = number, text = text, at = at, from = from)
}

# The numbers of the law of a term or of a block as rows, for summary().
hyper_print_rows <- function(v, path, values, indent, written = printed_hyper(v, path, values, names(v$subformulas)), as = stats::setNames(written, written)) {
  equal <- intersect(written, names(v$equal))
  same <- do.call(rbind, lapply(equal, function(nm) print_row(indent, as[[nm]], text = paste0("= ", v$equal[[nm]]))))
  written <- setdiff(written, equal)
  at <- match(paste0(path, ":", written), values$hyper$name)
  at <- at[!is.na(at)]
  if (length(at) == 0L) {
    return(same)
  }
  names <- printed_name(unname(as[substring(values$hyper$name[at], nchar(path) + 2L)]), v)
  said <- trimws(said_of_state(values$hyper$state[at]))
  rbind(print_row(indent, names, values$hyper$estimate[at], ifelse(nzchar(said), said, NA), at, "hyper"), same)
}

coefficient_print_rows <- function(at, prefix, values, indent) {
  rows <- values$coefficients[at, ]
  text <- trimws(said_of_state(rows$state))
  text[rows$state == "left_out"] <- "a linear combination of the others"
  if (!is.null(rows$pieces)) text[rows$pieces > 1L] <- paste("in", rows$pieces[rows$pieces > 1L], "pieces")
  print_row(indent, substring(rows$name, nchar(prefix) + 2L), rows$estimate, ifelse(nzchar(text), text, NA), at, "coefficients")
}

# The name of a parameter and its link. The columns that a partial correlation is given are in its brackets:
# `cor[b, c | a], rhobit link`, `cor[lag 2 | lag 1], rhobit link`.
equation_title <- function(name, link, between = "") {
  given <- regmatches(link, regexec("^(.*) given (.*)$", link))[[1L]]
  if (length(given) == 3L) {
    name <- sub("\\]$", paste0(" | ", given[3L], "]"), name)
    link <- given[2L]
  }
  paste0(name, between, if (nzchar(link)) paste0(", ", link))
}

# The categories of an ordered response, from the lowest.
categories_of <- function(made) levels(made$columns[[as.character(made$model@response@values[[1L]]$expression)]])

# "logit link of P(Y > 1)" with the name of the category in place of its number.
with_category_names <- function(link, categories) {
  start <- regexpr("P(Y", link, fixed = TRUE)
  if (start < 0L) return(link)
  comparison <- substring(link, start)
  at <- gregexpr("\\b[0-9]+\\b", comparison)
  regmatches(comparison, at) <- lapply(regmatches(comparison, at), function(k) categories[as.integer(k)])
  paste0(substring(link, 1L, start - 1L), comparison)
}

equation_print_rows <- function(eq, path, values, indent) {
  link <- eq@link
  # the text for `mu` is about any k, "k + 1" included
  if (values$ordinal && startsWith(path, "mu[")) link <- with_category_names(link, categories_of(values$fit@data))
  out <- list(print_row(indent, equation_title(eq@parameter, link)))
  inside <- indent + 2L
  if (length(eq@same_as) > 0L) {
    return(rbind(out[[1L]], print_row(inside, paste0("the same as `", eq@same_as, "`"))))
  }
  linear <- unlist(values$fit@data$linear[[path]]$names, use.names = FALSE)
  for (nm in linear) {
    full <- paste0(path, ":", nm)
    k <- if (path == "mu" && values$ordinal) comparisons_of(values$fit@data)
    separate <- match(paste0("mu[", k, "]:", nm, recycle0 = TRUE), values$coefficients$name)
    out[[length(out) + 1L]] <- if (length(separate) > 0L && !anyNA(separate)) {
      rows <- coefficient_print_rows(separate, "mu", values, inside + 2L)
      rows$left <- paste("k =", categories_of(values$fit@data)[k])
      rbind(print_row(inside, nm), rows)
    } else if (!is.null(eq@equal[[nm]])) {
      print_row(inside, nm, text = paste0("= ", eq@equal[[nm]]))
    } else {
      coefficient_print_rows(values$at[[full]], path, values, inside)
    }
  }
  for (tm in eq@terms) {
    # summary() has an empty line between the terms of an equation of the distrib
    if (isTRUE(values$table) && indent == 0L && length(out) > 1L) out <- c(out, list(print_row(0L, "")))
    out <- c(out, list(term_print_rows(tm, paste0(path, ":", tm@label), values, inside)))
  }
  do.call(rbind, out)
}

# The effective degrees of freedom of a term, `all`, and of each column of its random effects or level of its `by`, `each`.
edf_text <- function(tm, path, edf) {
  if (tm@kind != "random" && !(path %in% names(edf))) return(NULL)
  own <- edf[tm@kind %in% c("random", "s", "te") & startsWith(as.character(names(edf)), paste0(path, ":"))]
  all <- if (path %in% names(edf)) edf[[path]] else if (length(own) > 0L) sum(own)
  if (is.null(all)) return(NULL)
  short <- function(x) sprintf("%.2f", x)
  each <- paste(substring(names(own), nchar(path) + 2L), vapply(own, short, ""), recycle0 = TRUE)
  list(all = paste("edf", short(all)), each = each[length(each) > 1L])
}

# Whether the correlation matrix of three effects or more, whose hyperparameters are below `path`, is singular.
has_singular_matrix <- function(v, path, values) {
  together <- names(Filter(function(d) isTRUE(d$together), v$domains))
  # the correlations of an effect that goes to 0 are 0, and the matrix is not singular
  ended <- values$hyper$state == "boundary" & values$hyper$estimate != 0
  if (any(ended[values$hyper$name %in% paste0(path, ":", together)])) return(TRUE)
  # of a free covariance matrix, by the rows of with_sd_and_cor()
  cor <- startsWith(values$hyper$name, paste0(path, ":cor["))
  "covariance" %in% without_index(names(v$params)) && sum(cor) > 1L && any(ended[cor])
}

term_print_rows <- function(tm, path, values, indent) {
  v <- tm@values
  if (!is.null(v$same_as)) {
    return(print_row(indent, tm@label, text = paste0("= ", v$same_as)))
  }
  own_law <- !has_law_of_block(tm, values$whole) && !(tm@kind %in% c("nl", "break_points", "gas"))
  table <- isTRUE(values$table)
  # the sizes of the effects of a block with a law of its own
  b <- if (tm@kind == "random" && !own_law) values$whole[[v$block]]
  sizes <- if (!is.null(b)) {
    root <- substring(path, 1L, nchar(path) - nchar(tm@label) - 1L)
    sizes_of_term(b, printed_hyper(b, b$block, values, names(b$subformulas)), root, v$columns)
  }
  edf <- if (table) edf_text(tm, path, values$edf)
  numbers <- if (!table) {
    c(if (own_law) hyper_text(v, path, values), if (length(sizes) > 0L) hyper_text(b, b$block, values, names(sizes), sizes))
  }
  laws <- if (tm@kind == "random" && own_law) laws_of_effects(tm)
  # the distribs of several columns go on a line of their own when they are not the same
  laws_below <- if (length(laws) > 1L) print_row(indent + 2L, strwrap(paste0("(", paste(laws, collapse = ", "), ")"), width = getOption("width") - indent - 1L, exdent = 1L))
  said <- c(
    if (length(laws) == 1L) laws,
    if (!is.null(v$block)) paste0("in block `", v$block, "`"),
    edf = edf$all,
    numbers,
    if (tm@kind == "random") {
      counted(nlevels(values$fit@data$columns[[v$grouping]]), "level")
    },
    if (own_law && has_singular_matrix(v, path, values)) "singular correlation matrix"
  )
  too_long <- function(said) indent + nchar(tm@label) + 2L + nchar(paste(said, collapse = ", ")) > getOption("width")
  # the numbers of print() go one for each line when their line would be longer than the console
  apart <- !table && too_long(said)
  if (apart) said <- said[!(said %in% numbers)]
  # and so do the edf of each column
  below <- NULL
  if (length(edf$each) > 0L) {
    long <- said
    long["edf"] <- paste0(edf$all, " (", paste(edf$each, collapse = ", "), ")")
    if (!too_long(long)) {
      said <- long
    } else {
      # a name stays on the line of its number
      each <- paste0("(", paste(gsub(" ", "\u00a0", edf$each), collapse = ", "), ")")
      lines <- strwrap(each, width = getOption("width") - indent - 1L, exdent = 1L)
      below <- print_row(indent + 2L, gsub("\u00a0", " ", lines))
    }
  }
  out <- rbind(print_row(indent, tm@label, text = if (length(said) > 0L) paste(said, collapse = ", ") else NA_character_), laws_below, below)
  if ((table || apart) && own_law) out <- rbind(out, hyper_print_rows(v, path, values, indent + 2L))
  if ((table || apart) && length(sizes) > 0L) out <- rbind(out, hyper_print_rows(b, b$block, values, indent + 2L, names(sizes), sizes))
  if (tm@kind == "penalized") {
    at <- values$of[[path]]
    # the coefficients that the penalty sets to 0 are counted
    left <- at[values$coefficients$state[at] != "at_kink"]
    zeros <- length(at) - length(left)
    if (length(left) > 20L) {
      # ponytail: a count for a long term; coef() has the numbers
      out <- rbind(out, print_row(indent + 2L, paste0(length(at), " coefficients, ", zeros, " of them 0")))
    } else {
      if (length(left) > 0L) out <- rbind(out, coefficient_print_rows(left, path, values, indent + 2L))
      if (zeros > 0L) {
        are <- if (zeros == 1L) "is" else "are"
        out <- rbind(out, print_row(indent + 2L, paste0(zeros, " of ", length(at), " coefficients ", are, " 0")))
      }
    }
  }
  for (nm in names(v$subformulas)) {
    rows <- equation_print_rows(v$subformulas[[nm]], paste0(path, ":", nm), values, indent + 2L)
    # a number of a break-point or of a recursion without explanatory variables or random effects is one row, without `(Intercept)`
    natural <- nrow(rows) == 2L && isTRUE(values$natural$natural[rows$at[2L]])
    # but on the scale of the partial autocorrelations, which is not that of the coefficient, the title stays
    if (tm@kind %in% c("break_points", "gas") && !natural && nrow(rows) == 2L && rows$left[2L] == "(Intercept)" &&
        !identical(v$subformulas[[nm]]@link, partial_scale)) {
      rows <- transform(rows[2L, ], indent = rows$indent[1L], left = if (tm@kind == "gas") nm else rows$left[1L])
    }
    # a parameter of a nonlinear curve or the coefficient of a past level is one row too, on its natural scale
    if (natural) {
      rows <- transform(
        rows[2L, ], indent = rows$indent[1L], left = nm, number = values$natural$estimate[at], from = "natural"
      )
    }
    out <- rbind(out, rows)
  }
  start <- is.null(v$subformulas$init) & startsWith(values$coefficients$name, paste0(path, ":init:"))
  if (any(start)) {
    rows <- coefficient_print_rows(which(start), paste0(path, ":init"), values, indent + 4L)
    out <- if (identical(rows$left, "(Intercept)")) {
      rows[c("indent", "left")] <- list(indent + 2L, "init")
      rbind(out, rows)
    } else {
      rbind(out, print_row(indent + 2L, "init"), rows)
    }
  }
  out
}

# The coefficients, where the constant of a parameter of a nonlinear curve (`natural` TRUE) is the parameter itself: its
# standard error is that of the delta method, its interval that of the link brought back, and it has no test against 0
# unless the link is the identity. So are the coefficients of the past levels of a gas(); with more than one lag they come
# from all their estimates together, whose covariances `covariance_of()` gives, and the interval is estimate and error.
natural_numbers <- function(m, coefficients, covariance_of = NULL) {
  coefficients$natural <- FALSE
  visit <- function(eq, path) {
    for (tm in eq@terms) {
      own <- paste0(path, ":", tm@label)
      for (nm in names(tm@values$subformulas)) {
        inner <- paste0(own, ":", nm)
        at <- match(paste0(inner, ":(Intercept)"), coefficients$name)
        past_level <- tm@kind == "gas" && startsWith(nm, "xi[") && tm@values$subformulas[[nm]]@link == "atanh link"
        if ((tm@kind == "nl" || past_level) && !is.na(at)) {
          back <- if (past_level) tanh else function(x) link_inverse(tm@values$links[[nm]], x)
          eta <- coefficients$estimate[at]
          step <- 1e-5 * max(1, abs(eta))
          coefficients$natural[at] <<- TRUE
          coefficients$estimate[at] <<- back(eta)
          coefficients$se[at] <<- coefficients$se[at] * abs(back(eta + step) - back(eta - step)) / (2 * step)
          # print() of a fit has the estimates only
          if (!is.null(coefficients$lower)) {
            ends <- back(c(coefficients$lower[at], coefficients$upper[at]))
            coefficients$lower[at] <<- min(ends)
            coefficients$upper[at] <<- max(ends)
            if (past_level || tm@values$links[[nm]]@name != "identity") coefficients[at, c("wald", "p")] <<- NA_real_
          }
        }
        visit(tm@values$subformulas[[nm]], inner)
      }
      lags <- if (tm@kind == "gas" && tm@values$subformulas[["xi[1]"]]@link == partial_scale) paste0("xi[", seq_len(tm@values$q), "]")
      at <- match(paste0(own, ":", lags, ":(Intercept)", recycle0 = TRUE), coefficients$name)
      # each coefficient depends on all of them: with a variable in one equation there is no single number for the others
      constant <- vapply(tm@values$subformulas[lags], function(e) identical(e@columns, "(Intercept)") && length(e@terms) == 0L, TRUE)
      if (length(at) > 0L && !anyNA(at) && all(constant)) {
        a <- coefficients$estimate[at]
        coefficients$natural[at] <<- TRUE
        coefficients$estimate[at] <<- stationary_coefficients(a)
        if (!is.null(coefficients$lower)) {
          se <- rep(NA_real_, length(at))
          if (!is.null(covariance_of) && all(is.finite(coefficients$se[at]))) {
            by <- vapply(seq_along(a), function(j) {
              step <- replace(numeric(length(a)), j, 1e-5)
              (stationary_coefficients(a + step) - stationary_coefficients(a - step)) / 2e-5
            }, a)
            se <- sqrt(diag(by %*% covariance_of(coefficients$name[at]) %*% t(by)))
          }
          z <- (coefficients$upper[at] - a) / coefficients$se[at]
          coefficients$se[at] <<- se
          coefficients$lower[at] <<- coefficients$estimate[at] - z * se
          coefficients$upper[at] <<- coefficients$estimate[at] + z * se
          coefficients[at, c("wald", "p")] <<- NA_real_
        }
      }
    }
  }
  for (p in names(m@equations)) visit(m@equations[[p]], p)
  coefficients
}

# Numbers of a column with the same decimals. Those from 1e5 have their own, and the scientific notation is only for the
# numbers from 1e10 and, when the column needs it, below 1e-4.
decimals <- function(x, digits) {
  size <- ifelse(is.finite(x), abs(x), 0)
  written <- function(at, ...) trimws(format(x[at], digits = digits, ...))
  out <- character(length(x))
  huge <- size >= 1e10
  large <- size >= 1e5 & !huge
  out[huge] <- vapply(x[huge], format, "", digits = digits, scientific = TRUE)
  out[large] <- written(large, scientific = FALSE)
  others <- !huge & !large
  out[others] <- written(others)
  if (any(grepl("e", out[others], fixed = TRUE))) {
    small <- others & size > 0 & size < 1e-4
    out[small] <- vapply(x[small], format, "", digits = digits, scientific = TRUE)
    out[others & !small] <- written(others & !small, scientific = FALSE)
  }
  out
}

format_print_rows <- function(rows) {
  left <- paste0(strrep(" ", rows$indent), rows$left)
  numbers <- !is.na(rows$number) | rows$text %in% "a linear combination of the others"
  shown <- rep("", nrow(rows))
  if (any(numbers)) {
    # the numbers of the effects have their own decimals, and so have the smoothing parameters, often very small
    kind <- (rows$from[numbers] %in% "hyper") + startsWith(rows$left[numbers], "lambda")
    for (g in split(which(numbers), kind)) shown[g] <- decimals(rows$number[g], 4L)
    shown[numbers] <- format(shown[numbers], justify = "right")
  }
  texts <- ifelse(is.na(rows$text), "", rows$text)
  said <- nzchar(shown) | nzchar(texts)
  width <- max(0L, nchar(left[said]))
  left[said] <- paste0(left[said], strrep(" ", width + 2L - nchar(left[said])))
  out <- paste0(left, shown, ifelse(numbers & nzchar(texts), "  ", ""), texts)
  sub(" +$", "", out)
}

format_fit <- function(f) {
  values <- fit_values(f)
  values$hyper <- with_sd_and_cor(values$hyper, f)
  values$natural <- natural_numbers(f@data$model, values$coefficients)
  values$zeros <- zero_loadings(f@data$model)
  ended <- convergence(f)
  if (ended@state != "not_converged") values$matrix <- constant_tables(f)
  c(fit_head(f, ended), fit_blocks(f, values, format_print_rows))
}

# The first line of a block, with a title or without.
ruled <- function(title) trimws(paste("---", gsub(" +", " ", title)))

fit_head <- function(f, ended) {
  # a hyperparameter at the end of its domain shows by its value; a coefficient does not
  said <- ended@state == "boundary" && any(coefficient_rows(f)$state == "boundary")
  c(
    model_title(f@model, "Laplace fit of "),
    paste0(
      "observations: ", f@data$rows, if (!is.null(f@data$censoring)) paste0(" (", f@data$censoring, ")"),
      if (!is.null(f@data$weighted_by)) paste0(", weights = `", f@data$weighted_by, "`")
    ),
    state_lines(ended),
    if (said && nzchar(ended@reason)) strwrap(ended@reason, width = 80L, indent = 2L, exdent = 2L),
    if (!is.null(f@options$outer_criterion)) paste("outer criterion:", option_text(f@options$outer_criterion)),
    if (!is.null(f@options$sparse_criterion)) paste("sparse criterion:", option_text(f@options$sparse_criterion))
  )
}

# An option as it is written, with the arguments that differ from the defaults.
option_text <- function(option) {
  only <- function(o, n) {
    o@values <- o@values[n]
    call_text(o)
  }
  usual <- get(option@name)()
  # by their text: a class is not identical to itself in a fit that was saved and read again
  option@values <- option@values[vapply(names(option@values), function(n) only(option, n) != only(usual, n), TRUE)]
  call_text(option)
}

# A block of lines for each equation, for the copula and for each block of effects, with two empty lines between them.
fit_blocks <- function(f, values, format_rows) {
  m <- f@data$model
  lines <- character(0)
  # the first line of a block is its title
  add <- function(block) {
    if (is.list(block)) block <- format_pair_table(block, isTRUE(values$table))
    lines <<- c(lines, "", if (length(lines) > 0L) "", ruled(block[1L]), block[-1L])
  }
  add_table <- function(table, equations, prefix) {
    for (p in names(table)) {
      # every comparison between ordered categories has an equation of its own
      if (p == "mu" && values$ordinal && length(comparisons_of(f@data)) == 0L) next
      of_matrix <- Filter(function(g) paste0(prefix, p) %in% g$parameters, values$matrix)
      if (length(of_matrix) > 0L) {
        if (paste0(prefix, p) == of_matrix[[1L]]$parameters[1L]) for (block in of_matrix[[1L]]$blocks) add(block)
        next
      }
      add(if (!is.null(table[[p]]$held)) {
        held_text(p, table[[p]])
      } else {
        format_rows(equation_print_rows(equations[[p]], paste0(prefix, p), values, 0L))
      })
      for (zero in values$zeros[[p]]) add(c(zero, "  0 (fixed)"))
    }
  }
  add_table(m@parameters, m@equations, "")
  first <- which(startsWith(values$coefficients$name, "init["))
  of_init <- Filter(function(g) "init" %in% g$parameters, values$matrix)
  if (length(of_init) > 0L) {
    add(of_init[[1L]]$blocks[[1L]])
  } else if (length(first) > 0L) {
    rows <- coefficient_print_rows(first, "init", values, 2L)
    rows$left <- sub(":.*", "", values$coefficients$name[first])
    title <- paste0("init, log ratio to starting in state ", m@distrib@values$states)
    add(format_rows(rbind(print_row(0L, title), rows)))
  }
  if (S7::S7_inherits(m@distrib, copula_class)) {
    add_table(m@copula_parameters, m@copula_equations, "copula:")
  }
  for (b in m@blocks) {
    # those of the random effects are beside their terms
    written <- printed_hyper(b, b$block, values, names(b$subformulas))
    rest <- setdiff(written, unlist(lapply(b$roots, function(r) names(sizes_of_term(b, written, r)))))
    said <- if (isTRUE(values$table) && b$block %in% names(values$edf) &&
                !any(values$fit@names$effects[[b$block]]$paths %in% names(values$edf))) sprintf("edf %.2f", values$edf[[b$block]])
    law <- if (b$kind == "random") {
      name <- b$distrib@name
      paste0(", ", if (S7::S7_inherits(b$distrib, copula_class)) sub("_copula", " copula", name, fixed = TRUE) else paste(name, "distrib"))
    }
    rows <- rbind(print_row(0L, paste0(block_title(b), law, if (has_singular_matrix(b, b$block, values)) ", singular correlation matrix"), text = said %||% NA_character_), hyper_print_rows(b, b$block, values, 2L, rest))
    for (nm in names(b$subformulas)) {
      rows <- rbind(rows, equation_print_rows(b$subformulas[[nm]], paste0(b$block, ":", nm), values, 2L))
    }
    add(format_rows(rows))
  }
  lines
}

S7::method(print, fit_class) <- function(x, ...) {
  cat(format_fit(x), sep = "\n")
  invisible(x)
}

S7::method(print, check_class) <- function(x, ...) {
  k <- x@counts
  cat(sub("[ ,]*$", "", x@title), paste0(k$what, ": ", k$count, ifelse(nzchar(k$detail), paste0(" (", k$detail, ")"), "")), sep = "\n")
  invisible(x)
}
