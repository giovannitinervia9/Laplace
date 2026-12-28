nl_functions <- c(
  "exp", "log", "log1p", "expm1", "sqrt",
  "sin", "cos", "tan", "sinh", "cosh", "tanh",
  "erfc", "plogis", "pnorm", "pgumbel", "pcloglog",
  "softplus", "lgamma", "exprel", "reciprocal_gamma"
)

read_fn <- function(expr, where) {
  if (is.numeric(expr) && length(expr) == 1L && is.finite(expr)) {
    return(list(names = character(0), references = character(0)))
  }
  if (is.symbol(expr)) {
    nm <- as.character(expr)
    if (nm == "pi") {
      return(list(names = character(0), references = character(0)))
    }
    return(list(names = nm, references = character(0)))
  }
  if (is.call(expr) && is.symbol(expr[[1L]])) {
    op <- as.character(expr[[1L]])
    if (op == "(" && length(expr) == 2L) {
      return(read_fn(expr[[2L]], where))
    }
    if (op %in% c("+", "-") && length(expr) == 2L) {
      return(read_fn(expr[[2L]], where))
    }
    if (op %in% c("+", "-", "*", "/", "^") && length(expr) == 3L) {
      a <- read_fn(expr[[2L]], where)
      b <- read_fn(expr[[3L]], where)
      return(list(
        names = unique(c(a$names, b$names)),
        references = unique(c(a$references, b$references))
      ))
    }
    if (op %in% c("predictor_of", "value_of")) {
      ref <- read_reference(expr, where)
      return(list(names = character(0), references = ref$text))
    }
    if (op %in% nl_functions) {
      if (length(expr) != 2L) {
        stop_laplace(
          code = "invalid_value",
          sentence = paste0("`", op, "()` takes one argument here."),
          where = where,
          argument = "fn"
        )
      }
      return(read_fn(expr[[2L]], where))
    }
    what <- if (make.names(op) != op) expr_text(expr) else paste0(op, "()")
    stop_laplace(
      code = "invalid_value",
      sentence = paste0("`", what, "` cannot be used in `fn`."),
      remedy = paste0("The functions are ", quoted(nl_functions), "."),
      where = where,
      argument = "fn"
    )
  }
  stop_laplace(
    code = "invalid_value",
    sentence = paste0("`", expr_text(expr), "` cannot be used in `fn`."),
    where = where,
    argument = "fn"
  )
}

read_nl <- function(call, env, eq_where) {
  where <- paste0(eq_where, ", term `", expr_text(call), "`")
  sig <- c("fn", "params", "subformulas", "links", "start", "label")
  m <- match_term(call, sig, where)
  has_unnamed <- length(m$variables) > 0L
  has_named <- "fn" %in% names(m$named)
  if (!has_unnamed && !has_named) {
    stop_laplace("missing_argument", "`fn` is required in `nl()`.", where = where, argument = "fn")
  }
  if (length(m$variables) > 1L || (has_unnamed && has_named)) {
    stop_laplace("invalid_value", "every other argument of `nl()` has its name.", where = where)
  }
  fn_expr <- if (has_unnamed) m$variables[[1L]] else m$named$fn
  sf_val <- optional(m, "subformulas", env, NULL)

  is_curve <- is.call(fn_expr) && is.symbol(fn_expr[[1L]]) && (as.character(fn_expr[[1L]]) %in% names(ready_curves))
  if (is_curve) {
    cname <- as.character(fn_expr[[1L]])
    spec <- ready_curves[[cname]]
    default_label <- paste0("nl(", cname, ")")
    where <- paste0(eq_where, ", term `", default_label, "`")
    cm <- match_term(fn_expr, spec$data, where)
    if (length(cm$variables) > 0L) {
      stop_laplace(
        code = "invalid_value",
        sentence = paste0("every argument of `", cname, "()` must be named."),
        remedy = paste0("The arguments are ", quoted(spec$data), "."),
        where = where
      )
    }
    curve_data <- character(0)
    for (d_arg in spec$data) {
      if (!(d_arg %in% names(cm$named))) {
        stop_laplace(
          code = "missing_argument",
          sentence = paste0("`", d_arg, "` is required in `", cname, "()`."),
          where = where,
          argument = d_arg
        )
      }
      curve_data[[d_arg]] <- column_name(cm$named[[d_arg]], paste0("`", d_arg, "` in `", cname, "()`"), where)
    }
    p_val <- optional(m, "params", env, NULL)
    if (!is.null(p_val)) {
      stop_laplace(
        code = "invalid_value",
        sentence = paste0("`params` cannot be given with a built-in curve: its parameters are ", quoted(names(spec$parameters)), "."),
        where = where,
        argument = "params"
      )
    }
    params <- names(spec$parameters)
    fn_formula <- NULL
    curve_info <- list(name = cname, data = curve_data)
    data_cols <- character(0)
    refs <- character(0)
    default_links <- stats::setNames(
      lapply(params, function(p) if (p %in% spec$positive) log_link() else identity_link()),
      params
    )
  } else {
    default_label <- "nl()"
    where <- paste0(eq_where, ", term `nl()`")
    if (is.symbol(fn_expr)) {
      fn_val <- get0(as.character(fn_expr), envir = env)
    } else if (is.call(fn_expr) && identical(fn_expr[[1L]], quote(`~`))) {
      fn_val <- eval(fn_expr, env)
    } else {
      fn_val <- NULL
    }
    if (!inherits(fn_val, "formula")) {
      stop_laplace(
        code = "invalid_value",
        sentence = paste0(
          "`fn` must be a one-sided formula, `~ a * x`, or a ready curve, not `", expr_text(fn_expr), "`."
        ),
        where = where,
        argument = "fn"
      )
    }
    if (length(fn_val) != 2L) {
      stop_laplace("invalid_value", "`fn` must be one-sided.", where = where, argument = "fn")
    }
    fn_info <- read_fn(fn_val[[2L]], where)
    p_val <- optional(m, "params", env, NULL)
    if (!is.null(p_val)) {
      if (!is.character(p_val) || anyNA(p_val) || any(!nzchar(p_val))) {
        stop_laplace("invalid_value", "`params` must be a character vector of parameter names.", where = where, argument = "params")
      }
      if (anyDuplicated(p_val)) {
        stop_laplace(
          code = "conflict",
          sentence = paste0("`", p_val[anyDuplicated(p_val)], "` is given twice in `params`."),
          where = where,
          argument = "params"
        )
      }
    }
    sf_lhs <- if (is.list(sf_val) && !inherits(sf_val, "formula")) {
      subformula_names(sf_val)
    } else {
      character(0)
    }
    params <- unique(c(p_val, sf_lhs))
    if (length(params) == 0L) {
      stop_laplace(
        code = "missing_argument",
        sentence = "`params` is needed: which names in `fn` are parameters?",
        where = where,
        argument = "params"
      )
    }
    for (p in params) {
      if (p == "pi") {
        stop_laplace("invalid_value", "`pi` is a constant and cannot be a parameter.", where = where, argument = "params")
      }
      if (!(p %in% fn_info$names)) {
        unknown_name(p, fn_info$names, where, argument = "params")
      }
    }
    fn_formula <- fn_val
    curve_info <- NULL
    data_cols <- setdiff(fn_info$names, params)
    refs <- fn_info$references
    default_links <- stats::setNames(rep(list(identity_link()), length(params)), params)
  }

  norm_params <- gsub(" ", "", params, fixed = TRUE)
  matches <- function(nm) params[norm_params == nm]
  given_links <- check_links(optional(m, "links", env, NULL), matches, params, where)
  for (nm in names(given_links)) {
    default_links[[nm]] <- given_links[[nm]]
  }

  link_of <- function(p) link_text(default_links[[p]])
  subformulas <- read_term_subformulas(sf_val, params, matches, link_of, where, fill = params)

  start_val <- optional(m, "start", env, NULL)
  start <- numeric(0)
  if (!is.null(start_val)) {
    start <- check_values(start_val, "start", where)
    for (nm in names(start)) {
      if (!(nm %in% params)) {
        unknown_name(nm, params, where, argument = "start")
      }
      if (!("(Intercept)" %in% subformulas[[nm]]@columns)) {
        stop_laplace(
          code = "invalid_value",
          sentence = paste0("`", nm, "` has no intercept, so it takes no starting value."),
          where = where,
          argument = "start"
        )
      }
      lname <- default_links[[nm]]@name
      if (lname %in% c("log", "softplus")) {
        check_domain(nm, start[[nm]], 0, Inf, where)
      } else if (lname %in% c("logit", "probit", "cauchit", "cloglog", "loglog")) {
        check_domain(nm, start[[nm]], 0, 1, where)
      }
    }
  }

  label <- check_label(optional(m, "label", env, NULL), where)
  term_class(
    kind = "nl",
    label = if (is.null(label)) default_label else label,
    text = default_label,
    values = list(
      fn = fn_formula,
      curve = curve_info,
      data = data_cols,
      subformulas = subformulas,
      start = start,
      links = default_links,
      references = refs
    )
  )
}
