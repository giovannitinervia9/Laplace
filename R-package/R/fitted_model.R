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
# out because it is a combination of others has no estimate and the state `left_out`.
coefficient_rows <- function(f, covariance = NULL) {
  table <- ask_fit(f, "coefficients", covariance = covariance)$coefficients
  out <- data.frame(
    name = coefficient_paths(table, f@names), estimate = table$estimate, se = table$standard_error, role = table$role,
    state = table$state, held_because = table$held_because, term = table$term
  )
  of_term <- !(paste0(f@names$terms[term_key(table$equation, table$term)]) == "NA")
  effect <- !nzchar(table$equation) & !(table$term %in% names(f@names$columns))
  out$owner <- ifelse(of_term, f@names$terms[term_key(table$equation, table$term)], "")
  if (any(effect)) out$owner[effect] <- owners_of_effects(out$name[effect], f)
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
#' With `all = TRUE`, the returned vector also includes smooth basis coefficients, `mu:s(age):unpenalized[1]` for its
#' unpenalized part and `mu:s(age):basis[1]` for the others, and
#' random effects of groups, such as `mu:random(1 | id):(Intercept)[a]` for level `a`.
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
#' - `"converged"`: the searches ended, and the second derivatives at the estimates confirm a minimum.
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
#' Printing shows the convergence state, `@reason`, and for each search (labeled `"maximization of the marginal likelihood"`
#' or `"maximization of the likelihood over the coefficients"`) the number of steps and the gain expected from another
#' step alongside its tolerance limit.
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
#'   sets to 0); and `@events` (data frame of the events of the fit, such as an integral that was approximated or a
#'   chosen rate at the end of its candidate values).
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
  reason <- names_of_model(value("reason"), object, where)
  stopped <- value("stopped_by_request") == 1
  convergence_class(
    state = value("state"),
    reason = if (stopped) "The function given in `progress` stopped it." else reason,
    stopped = stopped, seconds = value("elapsed_seconds"), starts = value("starts_tried"), searches = t$searches,
    curvatures = t$curvatures, boundary = t$boundary, at_kink = t$at_kink$coefficient, events = events_of(t$events, object, where)
  )
}

events_of <- function(events, f, where) {
  events <- events_in_words(events)
  events$text <- names_of_model(events$text, f, where)
  events
}

# The sentence of the library with the names of the model: `mu:random(1 | id):sigma`.
names_of_model <- function(sentence, f, where) {
  sentence <- plain_words(sentence)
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

state_words <- c(
  converged = "yes", boundary = "yes, with an estimate at the end of its domain", not_converged = "no", unknown = "not known"
)

S7::method(print, convergence_class) <- function(x, ...) {
  lines <- paste0("converged: ", state_words[[x@state]])
  if (nzchar(x@reason)) lines <- c(lines, strwrap(x@reason, width = 80L, indent = 2L, exdent = 2L))
  s <- x@searches
  for (i in seq_len(nrow(s))) {
    lines <- c(lines, paste0(
      "maximization of the ", if (s$search[i] == "criterion") "marginal likelihood" else "likelihood over the coefficients", ": ",
      counted(s$iterations[i], "step"), if (!is.na(s$decrement[i])) {
        paste0(", gain expected from another step ", format(s$decrement[i], digits = 2L), " (limit ", format(s$tolerance[i], digits = 2L), ")")
      }
    ))
  }
  if (x@starts > 1) lines <- c(lines, paste("starts tried:", x@starts))
  events <- x@events$text[nzchar(x@events$text)]
  lines <- c(lines, unlist(lapply(events, strwrap, width = 80L, exdent = 2L)), paste("time:", seconds_text(x@seconds)))
  cat(lines, sep = "\n")
  invisible(x)
}

# ---------------------------------------------------------------- print

# The numbers of a print, by name.
fit_values <- function(f, covariance = NULL) {
  rows <- coefficient_rows(f, covariance)
  hyper <- hyperparameter_rows(ask_fit(f, "hyperparameters")$hyperparameters, f@names)
  list(
    coefficients = rows, at = stats::setNames(seq_len(nrow(rows)), rows$name),
    of = split(seq_len(nrow(rows)), rows$owner), hyper = hyper, whole = whole_blocks(f@data$model),
    fit = f, ordinal = f@data$model@distrib@name == "ordinal"
  )
}

short_number <- function(x) vapply(x, format, "", digits = 3L)

said_of_state <- function(state) {
  words <- c(held = " (held)", boundary = " (at the end of its domain)")
  ifelse(state %in% names(words), words[state], "")
}

# `sigma 0.41, lambda 3.1`: the numbers of the law of a term or of a block, below `path`.
hyper_text <- function(v, path, values) {
  nms <- setdiff(names(v$params), names(v$subformulas))
  text <- vapply(nms, function(nm) {
    if (!is.null(v$equal[[nm]])) return(paste0(nm, " = ", v$equal[[nm]]))
    i <- match(paste0(path, ":", nm), values$hyper$name)
    if (is.na(i)) return("")
    paste0(nm, " ", short_number(values$hyper$estimate[i]), said_of_state(values$hyper$state[i]))
  }, "")
  text[nzchar(text)]
}

# The lines of a print are rows of `indent`, `left` and either `number` or `text`. summary() puts numbers in columns: `at` is
# the row of the table `from`, "coefficients" or "hyper", that has them.
print_row <- function(indent, left, number = NA_real_, text = NA_character_, at = NA_integer_, from = NA_character_) {
  data.frame(indent = indent, left = left, number = number, text = text, at = at, from = from)
}

# The numbers of the law of a term or of a block as rows, for summary().
hyper_print_rows <- function(v, path, values, indent) {
  at <- match(paste0(path, ":", setdiff(names(v$params), c(names(v$subformulas), names(v$equal)))), values$hyper$name)
  at <- at[!is.na(at)]
  if (length(at) == 0L) {
    return(NULL)
  }
  names <- substring(values$hyper$name[at], nchar(path) + 2L)
  # the two columns of each number of a correlation matrix
  links <- vapply(names, function(nm) as.character(v$params[[nm]] %||% ""), "")
  said <- trimws(paste(said_of_state(values$hyper$state[at]), ifelse(is_pair_text(links), links, "")))
  print_row(indent, names, values$hyper$estimate[at], ifelse(nzchar(said), said, NA), at, "hyper")
}

coefficient_print_rows <- function(at, prefix, values, indent) {
  rows <- values$coefficients[at, ]
  text <- trimws(said_of_state(rows$state))
  text[rows$state == "left_out"] <- "a linear combination of the others"
  print_row(indent, substring(rows$name, nchar(prefix) + 2L), rows$estimate, ifelse(nzchar(text), text, NA), at, "coefficients")
}

equation_print_rows <- function(eq, path, values, indent) {
  out <- list(print_row(indent, paste0(eq@parameter, if (nzchar(eq@link)) paste0(", ", eq@link))))
  inside <- indent + 2L
  if (length(eq@same_as) > 0L) {
    return(rbind(out[[1L]], print_row(inside, paste0("the same as `", eq@same_as, "`"))))
  }
  linear <- unlist(values$fit@data$linear[[path]]$names, use.names = FALSE)
  for (nm in linear) {
    full <- paste0(path, ":", nm)
    separate <- if (path == "mu" && values$ordinal) match(paste0("mu[", comparisons_of(values$fit@data), "]:", nm), values$coefficients$name)
    out[[length(out) + 1L]] <- if (length(separate) > 0L && !anyNA(separate)) {
      rows <- coefficient_print_rows(separate, "mu", values, inside + 2L)
      rows$left <- sub(":.*", "", values$coefficients$name[separate])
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

term_print_rows <- function(tm, path, values, indent) {
  v <- tm@values
  if (!is.null(v$same_as)) {
    return(print_row(indent, tm@label, text = paste0("= ", v$same_as)))
  }
  own_law <- !has_law_of_block(tm, values$whole) && !(tm@kind %in% c("nl", "break_points", "gas"))
  table <- isTRUE(values$table)
  said <- c(
    if (!is.null(v$block)) paste0("in block `", v$block, "`"),
    if (table && path %in% names(values$edf)) paste("edf", format(values$edf[[path]], digits = 3L)),
    if (own_law) hyper_text(if (table) list(params = v$equal, equal = v$equal) else v, path, values),
    if (tm@kind == "random") {
      counted(nlevels(values$fit@data$columns[[v$grouping]]), "level")
    }
  )
  out <- print_row(indent, tm@label, text = if (length(said) > 0L) paste(said, collapse = ", ") else NA_character_)
  if (table && own_law) out <- rbind(out, hyper_print_rows(v, path, values, indent + 2L))
  if (tm@kind == "penalized") {
    at <- values$of[[path]]
    if (length(at) > 20L) {
      # ponytail: a count for a long term; coef() has the numbers
      zero <- sum(values$coefficients$estimate[at] == 0)
      out <- rbind(out, print_row(indent + 2L, paste0(length(at), " coefficients, ", zero, " of them 0")))
    } else if (length(at) > 0L) {
      out <- rbind(out, coefficient_print_rows(at, path, values, indent + 2L))
    }
  }
  for (nm in names(v$subformulas)) {
    out <- rbind(out, equation_print_rows(v$subformulas[[nm]], paste0(path, ":", nm), values, indent + 2L))
  }
  start <- startsWith(values$coefficients$name, paste0(path, ":init:"))
  if (any(start)) {
    out <- rbind(out, print_row(indent + 2L, "init"), coefficient_print_rows(which(start), paste0(path, ":init"), values, indent + 4L))
  }
  out
}

format_print_rows <- function(rows) {
  left <- paste0(strrep(" ", rows$indent), rows$left)
  numbers <- !is.na(rows$number) | rows$text %in% "a linear combination of the others"
  shown <- rep("", nrow(rows))
  if (any(numbers)) shown[numbers] <- format(rows$number[numbers], digits = 4L)
  texts <- ifelse(is.na(rows$text), "", rows$text)
  said <- nzchar(shown) | nzchar(texts)
  width <- max(0L, nchar(left[said]))
  left[said] <- paste0(left[said], strrep(" ", width + 2L - nchar(left[said])))
  out <- paste0(left, shown, ifelse(numbers & nzchar(texts), "  ", ""), texts)
  sub(" +$", "", out)
}

format_fit <- function(f) {
  c(fit_head(f, convergence(f)), fit_blocks(f, fit_values(f), format_print_rows))
}

fit_head <- function(f, ended) {
  said <- c(
    paste0("converged: ", state_words[[ended@state]]),
    if (!is.null(f@options$outer_criterion)) paste0("outer criterion: ", f@options$outer_criterion@name, "()"),
    if (!is.null(f@options$sparse_criterion)) paste0("sparse criterion: ", f@options$sparse_criterion@name, "()")
  )
  title <- gsub(" +", " ", paste(model_title(f@model, "Laplace fit of "), collapse = " "))
  title <- wrap_line(paste0(title, ", ", counted(f@data$rows, "row")), 0L)
  lines <- c(title, paste(said, collapse = "      "))
  c(lines, if (ended@state != "converged" && nzchar(ended@reason)) strwrap(ended@reason, width = 80L, indent = 2L, exdent = 2L))
}

# A block of lines for each equation, for the copula and for each block of effects, each after an empty line.
fit_blocks <- function(f, values, format_rows) {
  m <- f@data$model
  lines <- character(0)
  add_table <- function(table, equations, prefix) {
    for (p in names(table)) {
      lines <<- c(lines, "", if (!is.null(table[[p]]$held)) {
        paste(p, held_text(table[[p]]))
      } else {
        format_rows(equation_print_rows(equations[[p]], paste0(prefix, p), values, 0L))
      })
    }
  }
  add_table(m@parameters, m@equations, "")
  first <- which(startsWith(values$coefficients$name, "init["))
  if (length(first) > 0L) {
    rows <- coefficient_print_rows(first, "init", values, 2L)
    rows$left <- sub(":.*", "", values$coefficients$name[first])
    title <- paste0("init, log ratio to starting in state ", m@distrib@values$states)
    lines <- c(lines, "", format_rows(rbind(print_row(0L, title), rows)))
  }
  if (S7::S7_inherits(m@distrib, copula_class)) {
    lines <- c(lines, "", copula_lines(m, values$whole)[1L])
    add_table(m@copula_parameters, m@copula_equations, "copula:")
  }
  for (b in m@blocks) {
    title <- paste0("block `", b$block, "`")
    rows <- if (isTRUE(values$table)) {
      rbind(print_row(0L, title), hyper_print_rows(b, b$block, values, 2L))
    } else {
      print_row(0L, title, text = paste(hyper_text(b, b$block, values), collapse = ", "))
    }
    for (nm in names(b$subformulas)) {
      rows <- rbind(rows, equation_print_rows(b$subformulas[[nm]], paste0(b$block, ":", nm), values, 2L))
    }
    lines <- c(lines, "", format_rows(rows))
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
