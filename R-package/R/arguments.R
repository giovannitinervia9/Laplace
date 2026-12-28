stop_laplace <- function(code, sentence, remedy = NULL, where = NULL, argument = NULL) {
  msg <- if (is.null(where)) sentence else paste0(where, ": ", sentence)
  if (!is.null(remedy)) {
    msg <- paste0(msg, "\n  ", remedy)
  }
  cond <- errorCondition(
    message = msg,
    class = c(paste0("laplace_error_", code), "laplace_error"),
    call = NULL,
    code = code,
    where = where,
    sentence = sentence,
    remedy = remedy,
    argument = argument
  )
  stop(cond)
}

quoted <- function(x) {
  paste(paste0("`", x, "`"), collapse = ", ")
}

did_you_mean <- function(name, candidates) {
  if (length(candidates) == 0L || !is.character(name) || length(name) != 1L || !nzchar(name)) {
    return(NULL)
  }
  d <- as.numeric(utils::adist(name, candidates, ignore.case = TRUE))
  best <- which.min(d)
  if (d[best] <= 2 && d[best] < nchar(name)) {
    candidates[best]
  } else {
    NULL
  }
}

exact_arguments <- function(fn) {
  call <- sys.call(-1L)
  arg_names <- names(call)[-1L]
  if (length(arg_names) == 0L) {
    return(invisible(NULL))
  }
  refuse_unknown_arguments(arg_names, names(formals(sys.function(-1L))), fn)
}

refuse_unknown_arguments <- function(arg_names, allowed, fn) {
  for (nm in arg_names) {
    if (nzchar(nm) && !(nm %in% allowed)) {
      where <- paste0("`", fn, "()`")
      near <- did_you_mean(nm, allowed)
      if (length(allowed) == 0L) {
        remedy <- "It takes no arguments."
      } else if (!is.null(near)) {
        remedy <- paste0("Did you mean `", near, "`? ", listed_choices("argument", allowed))
      } else {
        remedy <- listed_choices("argument", allowed)
      }
      stop_laplace(
        code = "unknown_argument",
        sentence = paste0("`", nm, "` is not an argument."),
        remedy = remedy,
        where = where,
        argument = nm
      )
    }
  }
  invisible(NULL)
}

# "The names are `a`, `b`.", or "The only name is `a`."
listed_choices <- function(what, choices) {
  paste0(if (length(choices) == 1L) paste("The only", what, "is ") else paste0("The ", what, "s are "), quoted(choices), ".")
}

unknown_name <- function(name, candidates, where, argument = NULL) {
  near <- did_you_mean(name, candidates)
  if (length(candidates) == 0L) {
    remedy <- NULL
  } else if (!is.null(near)) {
    remedy <- paste0("Did you mean `", near, "`? ", listed_choices("name", candidates))
  } else {
    remedy <- listed_choices("name", candidates)
  }
  stop_laplace(
    code = "unknown_name",
    sentence = paste0("there is no `", name, "` here."),
    remedy = remedy,
    where = where,
    argument = argument
  )
}

check_number <- function(x, argument, where, lower = -Inf, upper = Inf, whole = FALSE, closed = TRUE) {
  if (is.numeric(x) && length(x) != 1L) {
    ask <- if (whole) "must be one whole number" else "must be one number"
    stop_laplace(
      code = "invalid_value",
      sentence = paste0("`", argument, "` ", ask, ", not ", length(x), " values."),
      where = where,
      argument = argument
    )
  }
  if (!is.numeric(x) || is.na(x) || !is.finite(x)) {
    given <- if (is.numeric(x)) format(x) else paste(class(x), collapse = "/")
    ask <- if (whole) "must be a whole number" else "must be a number"
    stop_laplace(
      code = "invalid_value",
      sentence = paste0("`", argument, "` ", ask, ", not ", given, "."),
      where = where,
      argument = argument
    )
  }
  if (whole && x != round(x)) {
    stop_laplace(
      code = "invalid_value",
      sentence = paste0("`", argument, "` must be a whole number, not ", format(x), "."),
      where = where,
      argument = argument
    )
  }
  low_ok <- if (closed) x >= lower else x > lower
  high_ok <- if (closed) x <= upper else x < upper
  if (!low_ok || !high_ok) {
    if (is.finite(lower) && is.finite(upper)) {
      ask <- paste0("must be between ", format(lower), " and ", format(upper))
    } else if (is.finite(lower)) {
      ask <- if (closed) {
        paste0("must be at least ", format(lower))
      } else {
        paste0("must be greater than ", format(lower))
      }
    } else {
      ask <- if (closed) {
        paste0("must be at most ", format(upper))
      } else {
        paste0("must be less than ", format(upper))
      }
    }
    stop_laplace(
      code = "invalid_value",
      sentence = paste0("`", argument, "` ", ask, ", not ", format(x), "."),
      where = where,
      argument = argument
    )
  }
  as.double(x)
}

check_flag <- function(x, argument, where) {
  if (!is.logical(x) || length(x) != 1L || is.na(x)) {
    stop_laplace(
      code = "invalid_value",
      sentence = paste0("`", argument, "` must be TRUE or FALSE."),
      where = where,
      argument = argument
    )
  }
  x
}

check_object <- function(x, class, argument, where, example) {
  if (S7::S7_inherits(x, class)) {
    return(x)
  }
  remedy <- if (is.function(x)) {
    paste0("The parentheses are missing: write `", example, "`.")
  } else {
    NULL
  }
  stop_laplace(
    code = "invalid_value",
    sentence = paste0("`", argument, "` must be an object made by a function such as `", example, "`."),
    remedy = remedy,
    where = where,
    argument = argument
  )
}

check_values <- function(x, argument, where) {
  refuse <- function(code, sentence) stop_laplace(code, sentence, where = where, argument = argument)
  nms <- names(x)
  if (!(is.numeric(x) || is.list(x)) || length(x) == 0L || is.null(nms) || anyNA(nms) || any(!nzchar(nms))) {
    refuse("invalid_value", paste0("`", argument, "` needs a name for each number."))
  }
  finite <- vapply(x, function(v) is.numeric(v) && length(v) == 1L && is.finite(v), logical(1))
  if (!all(finite)) {
    refuse("invalid_value", paste0("`", nms[!finite][1L], "` in `", argument, "` must be one finite number."))
  }
  if (anyDuplicated(nms)) {
    refuse("conflict", paste0("`", nms[anyDuplicated(nms)], "` is given twice in `", argument, "`."))
  }
  vapply(x, as.double, double(1))
}

check_required <- function(is_missing, argument, where) {
  if (is_missing) {
    stop_laplace("missing_argument", paste0("`", argument, "` is required."), where = where, argument = argument)
  }
}

# Two ends, of which one may be left out.
check_ends <- function(lower, upper, where) {
  if (is.null(lower) && is.null(upper)) {
    stop_laplace("missing_argument", "give `lower`, `upper` or both.", where = where)
  }
  if (!is.null(lower)) {
    lower <- check_number(lower, "lower", where)
  }
  if (!is.null(upper)) {
    upper <- check_number(upper, "upper", where)
  }
  if (!is.null(lower) && !is.null(upper) && lower >= upper) {
    stop_laplace(
      code = "invalid_value",
      sentence = paste0("`lower` (", format(lower), ") must be less than `upper` (", format(upper), ")."),
      where = where
    )
  }
  list(lower = lower, upper = upper)
}

# A column of the data, named and not evaluated: `expr` is what the user wrote.
capture_column <- function(expr, env, argument, where) {
  if (is.null(expr)) {
    return(NULL)
  }
  column_name(expr, paste0("`", argument, "`"), where)
  list(expression = expr, environment = env)
}
