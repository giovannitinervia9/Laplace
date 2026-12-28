is_term_call <- function(expr) {
  is.call(expr) && is.symbol(expr[[1L]]) && (as.character(expr[[1L]]) %in% package_terms)
}

contains_package_term <- function(expr) {
  if (is_term_call(expr)) {
    return(TRUE)
  }
  if (is.call(expr)) {
    for (i in seq_along(expr)[-1L]) {
      if (contains_package_term(expr[[i]])) {
        return(TRUE)
      }
    }
  }
  FALSE
}

split_summands <- function(expr, sign = 1L) {
  if (is.call(expr) && is.symbol(expr[[1L]])) {
    op <- as.character(expr[[1L]])
    if (op == "+") {
      if (length(expr) == 2L) {
        return(split_summands(expr[[2L]], sign))
      }
      return(c(split_summands(expr[[2L]], sign), split_summands(expr[[3L]], sign)))
    }
    if (op == "-") {
      if (length(expr) == 2L) {
        return(split_summands(expr[[2L]], -sign))
      }
      return(c(split_summands(expr[[2L]], sign), split_summands(expr[[3L]], -sign)))
    }
    if (op == "(" && length(expr) == 2L && contains_package_term(expr[[2L]])) {
      return(split_summands(expr[[2L]], sign))
    }
  }
  list(list(expr = expr, sign = sign))
}

linear_columns <- function(formula, where) {
  if ("." %in% all.vars(formula)) {
    stop_laplace("invalid_value", "`.` has no meaning here: write the variables.", where = where)
  }
  tt <- stats::terms(formula)
  c(if (attr(tt, "intercept") == 1L) "(Intercept)", attr(tt, "term.labels"))
}

read_equation <- function(formula, parameter, link, where, own_terms = TRUE, main = FALSE) {
  env <- environment(formula)
  if (is.null(env)) {
    env <- emptyenv()
  }
  summands <- split_summands(formula[[3L]])
  linear_summands <- list()
  term_list <- list()

  for (s in summands) {
    if (is_term_call(s$expr)) {
      if (!own_terms) {
        stop_laplace(
          code = "not_available",
          sentence = paste0("`", expr_text(s$expr), "` cannot be used in the equation of `", parameter, "`."),
          remedy = "Only explanatory variables can be used there in this version.",
          where = where
        )
      }
      if (s$sign < 0L) {
        stop_laplace(
          code = "invalid_value",
          sentence = paste0("`", expr_text(s$expr), "` cannot be subtracted."),
          where = where
        )
      }
      if (identical(as.character(s$expr[[1L]]), "gas") && !main) {
        stop_laplace(
          code = "invalid_value",
          sentence = paste0("`gas()` can only stand in the equation of a parameter of the distrib, not of `", parameter, "`."),
          where = where
        )
      }
      term_list[[length(term_list) + 1L]] <- read_term(s$expr, env, where)
    } else if (contains_package_term(s$expr)) {
      is_interact <- is.call(s$expr) &&
        is.symbol(s$expr[[1L]]) &&
        (as.character(s$expr[[1L]]) %in% c(":", "*"))
      remedy <- if (is_interact) {
        "A curve for each level, or multiplied by a variable, is written `s(age, by = sex)`."
      } else {
        NULL
      }
      stop_laplace(
        code = "invalid_value",
        sentence = paste0("`", expr_text(s$expr), "` cannot combine a term with another expression."),
        remedy = remedy,
        where = where
      )
    } else {
      linear_summands[[length(linear_summands) + 1L]] <- s
    }
  }

  rhs <- quote(1)
  for (s in linear_summands) {
    op <- if (s$sign > 0L) quote(`+`) else quote(`-`)
    rhs <- call(as.character(op), rhs, s$expr)
  }
  linear_formula <- stats::as.formula(call("~", rhs), env = env)
  columns <- linear_columns(linear_formula, where)

  n_gas <- sum(vapply(term_list, function(tm) tm@kind == "gas", logical(1)))
  if (n_gas > 1L) {
    stop_laplace("conflict", "an equation takes one `gas()` only.", where = where)
  }

  bp_linear_vars <- character(0)
  for (tm in term_list) {
    if (tm@kind == "break_points" && isTRUE(tm@values$linear)) {
      v <- slope_column(tm)
      if (v %in% columns || v %in% bp_linear_vars) {
        stop_laplace(
          code = "conflict",
          sentence = paste0("the slope of `", tm@values$variable, "` is written twice."),
          remedy = "Write `linear = FALSE` in the term.",
          where = where
        )
      }
      bp_linear_vars <- c(bp_linear_vars, v)
    }
  }
  # the slope before the first break-point is a column of the equation, with the name that it has when it is written there
  for (v in bp_linear_vars) linear_formula[[2L]] <- call("+", linear_formula[[2L]], str2lang(v))
  columns <- c(columns, bp_linear_vars)

  seen <- character(0)
  for (tm in term_list) {
    lbl <- tm@label
    if (lbl %in% seen || lbl %in% columns) {
      stop_laplace(
        code = "conflict",
        sentence = paste0("`", lbl, "` is used more than once."),
        remedy = "Give one of them a `label`.",
        where = where
      )
    }
    seen <- c(seen, lbl)
  }

  equation_class(
    parameter = parameter,
    link = link,
    linear = linear_formula,
    columns = columns,
    terms = term_list
  )
}

check_subformula_list <- function(value, example, where) {
  if (is.null(value)) {
    return(list())
  }
  remedy <- paste0("Write `", example, "`.")
  if (inherits(value, "formula")) {
    stop_laplace(
      code = "invalid_value",
      sentence = "`subformulas` must be a list of formulas.",
      remedy = remedy,
      where = where,
      argument = "subformulas"
    )
  }
  if (!is.list(value)) {
    stop_laplace(
      code = "invalid_value",
      sentence = "`subformulas` must be a list of two-sided formulas.",
      remedy = remedy,
      where = where,
      argument = "subformulas"
    )
  }
  for (f in value) {
    if (!inherits(f, "formula") || length(f) != 3L) {
      stop_laplace(
        code = "invalid_value",
        sentence = "each element of `subformulas` must be a two-sided formula.",
        remedy = remedy,
        where = where,
        argument = "subformulas"
      )
    }
  }
  value
}

check_links <- function(value, matches, parameters, where) {
  if (is.null(value)) {
    return(list())
  }
  if (!is.list(value) ||
    (length(value) > 0L && (is.null(names(value)) || anyNA(names(value)) || any(!nzchar(names(value)))))) {
    stop_laplace("invalid_value", "`links` must be a named list of link objects.", where = where, argument = "links")
  }
  out <- list()
  for (nm in names(value)) {
    targets <- matches(gsub(" ", "", nm, fixed = TRUE))
    if (length(targets) == 0L) {
      unknown_name(nm, parameters, where, argument = "links")
    }
    lnk <- check_object(value[[nm]], link_class, nm, where, "log_link()")
    for (t in targets) {
      out[[t]] <- lnk
    }
  }
  out
}

read_term_subformulas <- function(value, parameters, matches, link_of, where, fill = character(0)) {
  value <- check_subformula_list(value, "subformulas = list(a ~ 1 + x)", where)
  norm_params <- gsub(" ", "", parameters, fixed = TRUE)
  seen_lhs <- character(0)
  exact_forms <- list()
  group_forms <- list()

  for (f in value) {
    lhs <- parameter_name(f[[2L]])
    if (lhs %in% seen_lhs) {
      stop_laplace(
        code = "conflict",
        sentence = paste0("`", lhs, "` has two equations."),
        where = where,
        argument = "subformulas"
      )
    }
    seen_lhs <- c(seen_lhs, lhs)
    targets <- matches(lhs)
    if (length(targets) == 0L) {
      unknown_name(lhs, parameters, where, argument = "subformulas")
    }
    if (lhs %in% norm_params) {
      exact_forms[[targets[1L]]] <- f
    } else {
      for (t in targets) {
        group_forms[[t]] <- f
      }
    }
  }

  assigned <- group_forms
  for (p in names(exact_forms)) {
    assigned[[p]] <- exact_forms[[p]]
  }

  out <- list()
  for (p in parameters) {
    if (p %in% names(assigned)) {
      eq_where <- paste0(where, ", equation of `", p, "`")
      out[[p]] <- read_equation(
        assigned[[p]],
        parameter = p,
        link = link_of(p),
        where = eq_where,
        own_terms = TRUE,
        main = FALSE
      )
    } else if (p %in% fill) {
      out[[p]] <- equation_class(
        parameter = p,
        link = link_of(p),
        linear = ~ 1,
        columns = "(Intercept)",
        terms = list()
      )
    }
  }
  out
}

all_terms <- function(equation, path) {
  out <- list()
  for (tm in equation@terms) {
    out[[length(out) + 1L]] <- list(path = path, term = tm)
    subs <- tm@values$subformulas
    if (is.list(subs) && length(subs) > 0L) {
      for (sub_eq in subs) {
        sub_path <- paste0(path, ":", tm@label, ":", sub_eq@parameter)
        out <- c(out, all_terms(sub_eq, sub_path))
      }
    }
  }
  out
}

# The column that `linear = TRUE` adds, as a formula calls it: with backticks when it is not a name of R.
slope_column <- function(tm) if (isTRUE(tm@values$linear)) deparse1(as.name(tm@values$variable), backtick = TRUE)
