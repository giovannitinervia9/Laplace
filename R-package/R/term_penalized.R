ready_penalties <- list(
  ridge = list(
    law = "gaussian1",
    params = list(
      sigma = list(lower = 0, upper = Inf)
    )
  ),
  lasso = list(
    law = "laplace2",
    params = list(
      lambda = list(lower = 0, upper = Inf, path = "n_lambda", path_default = 25, path_least = 2)
    )
  ),
  enet = list(
    law = "enet",
    params = list(
      lambda = list(lower = 0, upper = Inf, path = "n_lambda", path_default = 25, path_least = 2),
      alpha = list(lower = 0, upper = 1, path = "n_alpha", path_default = 5, path_least = 1)
    )
  ),
  scad = list(
    law = NULL,
    params = list(
      lambda = list(lower = 0, upper = Inf, path = "n_lambda", path_default = 25, path_least = 2),
      a = list(lower = 2, upper = Inf, default = 3.7, path = "n_a", path_default = 5, path_least = 1)
    )
  ),
  mcp = list(
    law = NULL,
    params = list(
      lambda = list(lower = 0, upper = Inf, path = "n_lambda", path_default = 25, path_least = 2),
      gamma = list(lower = 1, upper = Inf, default = 3, path = "n_gamma", path_default = 5, path_least = 1)
    )
  ),
  group_lasso = list(
    law = NULL,
    params = list(
      sigma = list(lower = 0, upper = Inf, path = "n_sigma", path_default = 25, path_least = 2)
    )
  )
)

# The `n` values tried for a parameter that the data do not place: the middles of `n` parts of (0, 1) for a proportion, and
# for `a` and `gamma` values at equal ratios of the distance from the lower end, from a quarter to four times the usual one.
shape_values <- function(name, n) {
  if (name == "alpha") return((seq_len(n) - 0.5) / n)
  spec <- ready_penalties[[c(a = "scad", gamma = "mcp")[[name]]]]$params[[name]]
  spec$lower + (spec$default - spec$lower) * if (n == 1L) 1 else 4^seq(-1, 1, length.out = n)
}

read_penalized <- function(call, env, eq_where) {
  fn <- as.character(call[[1L]])
  if (fn == "penalized") {
    read_penalized_custom(call, env, eq_where)
  } else {
    read_penalized_ready(call, fn, env, eq_where)
  }
}

read_penalized_x <- function(m, fn, env, where) {
  if (length(m$variables) == 0L) {
    stop_laplace("missing_argument", paste0("`", fn, "()` needs the columns."), where = where)
  }
  if (length(m$variables) > 1L) {
    joined <- paste(vapply(m$variables, expr_text, character(1)), collapse = " + ")
    stop_laplace(
      code = "invalid_value",
      sentence = paste0("`", fn, "()` takes one expression for the columns."),
      remedy = paste0("Write `", fn, "(", joined, ")`."),
      where = where
    )
  }
  x_expr <- m$variables[[1L]]
  x_txt <- expr_text(x_expr)
  if (contains_package_term(x_expr)) {
    stop_laplace(
      code = "invalid_value",
      sentence = paste0("`", fn, "()` takes columns of the data, not `", x_txt, "`."),
      where = where
    )
  }
  f <- stats::as.formula(call("~", x_expr), env = env)
  cols <- setdiff(linear_columns(f, where), "(Intercept)")
  if (length(cols) == 0L) {
    stop_laplace("invalid_value", paste0("`", fn, "()` needs at least one column."), where = where)
  }
  list(expr = x_txt, columns = cols, formula = f)
}

check_penalty_weights <- function(pw, where) {
  if (is.null(pw)) {
    return(NULL)
  }
  if (!is.numeric(pw) || length(pw) == 0L || anyNA(pw) || !all(is.finite(pw)) || !all(pw > 0)) {
    stop_laplace(
      code = "invalid_value",
      sentence = "`penalty_weights` must be finite positive numbers.",
      where = where,
      argument = "penalty_weights"
    )
  }
  as.double(pw)
}

check_groups <- function(groups, where) {
  if (is.null(groups)) {
    return(NULL)
  }
  if (!is.atomic(groups) || length(groups) == 0L || anyNA(groups)) {
    stop_laplace(
      code = "invalid_value",
      sentence = "`groups` must be an atomic vector without missing values.",
      where = where,
      argument = "groups"
    )
  }
  groups
}

ready_penalty_distrib <- function(law, where) {
  if (is.null(law)) {
    return(NULL)
  }
  d <- switch(
    law,
    gaussian1 = gaussian1_distrib(),
    laplace2 = laplace2_distrib(),
    enet = enet_distrib()
  )
  prepare_effect_univariate(d, where, what = "a coefficient")
}

check_diff_conflicts <- function(diff, penalty_weights, groups, where) {
  if (diff <= 0) {
    return(invisible(NULL))
  }
  if (!is.null(penalty_weights)) {
    stop_laplace(
      code = "invalid_value",
      sentence = "`penalty_weights` cannot be given together with `diff`.",
      where = where,
      argument = "penalty_weights"
    )
  }
  if (!is.null(groups)) {
    stop_laplace(
      code = "invalid_value",
      sentence = "`groups` cannot be given together with `diff`.",
      where = where,
      argument = "groups"
    )
  }
  invisible(NULL)
}

# The laws of coefficients with a kink, and the term that tries a path of values for each.
kink_laws <- c(laplace1 = "lasso", laplace2 = "lasso", enet = "enet", scad = "scad", mcp = "mcp")

penalized_term <- function(fn, x, label, ...) {
  default_label <- paste0(fn, "(", x$expr, ")")
  values <- list(
    fn = fn,
    expr = x$expr,
    columns = x$columns,
    formula = x$formula,
    distrib = NULL,
    hyper = numeric(0),
    params = character(0),
    path = integer(0),
    candidates = NULL,
    min_ratio = NULL,
    standardize = FALSE,
    penalty_weights = NULL,
    diff = 0,
    groups = NULL,
    block = NULL
  )
  extra <- list(...)
  for (nm in names(extra)) {
    values[nm] <- list(extra[[nm]])
  }
  term_class(
    kind = "penalized",
    label = if (is.null(label)) default_label else label,
    text = default_label,
    values = values
  )
}

read_penalized_ready <- function(call, fn, env, eq_where) {
  where <- paste0(eq_where, ", term `", expr_text(call), "`")
  spec <- ready_penalties[[fn]]
  is_group <- fn == "group_lasso"
  has_diff <- fn %in% c("ridge", "lasso")
  path_args <- unlist(lapply(spec$params, function(p) p$path), use.names = FALSE)
  has_min_ratio <- length(path_args) > 0L
  sig <- c(
    names(spec$params),
    path_args,
    if (has_min_ratio) "min_ratio",
    if (is_group) c("groups", "block") else c("standardize", "penalty_weights"),
    if (has_diff) "diff",
    "label"
  )
  m <- match_term(call, sig, where)
  x_res <- read_penalized_x(m, fn, env, where)
  default_label <- paste0(fn, "(", x_res$expr, ")")
  where <- paste0(eq_where, ", term `", default_label, "`")

  hyper <- numeric(0)
  path <- integer(0)
  candidates <- NULL
  for (p in names(spec$params)) {
    ps <- spec$params[[p]]
    # the number of values asks for a search as `NULL` does
    val <- optional(m, p, env, if (!isTRUE(ps$path %in% names(m$named))) ps$default)
    if (is.null(val)) {
      if (!is.null(ps$path)) {
        n_val <- check_number(optional(m, ps$path, env, ps$path_default), ps$path, where, lower = ps$path_least, whole = TRUE)
        path[[p]] <- as.integer(n_val)
      }
    } else if (is_group && is.numeric(val) && length(val) > 1L) {
      candidates <- sort(unique(vapply(val, check_number, 0, p, where, lower = ps$lower, upper = ps$upper, closed = FALSE)))
      path[[p]] <- length(candidates)
    } else {
      val <- check_number(val, p, where, lower = ps$lower, upper = ps$upper, closed = FALSE)
      hyper[[p]] <- val
      if (!is.null(ps$path) && (ps$path %in% names(m$named))) {
        check_number(eval(m$named[[ps$path]], env), ps$path, where, lower = ps$path_least, whole = TRUE)
      }
    }
  }

  min_ratio <- if (has_min_ratio) {
    check_number(optional(m, "min_ratio", env, 1e-4), "min_ratio", where, lower = 0, upper = 1, closed = FALSE)
  } else {
    NULL
  }
  diff <- if (has_diff) {
    check_number(optional(m, "diff", env, 0), "diff", where, lower = 0, upper = 3, whole = TRUE)
  } else {
    0
  }
  standardize <- if (is_group) {
    FALSE
  } else {
    st <- check_flag(optional(m, "standardize", env, TRUE), "standardize", where)
    if (diff > 0) FALSE else st
  }
  pw <- if (is_group) NULL else check_penalty_weights(optional(m, "penalty_weights", env, NULL), where)
  check_diff_conflicts(diff, pw, NULL, where)
  groups <- if (is_group) check_groups(optional(m, "groups", env, NULL), where) else NULL
  block <- if (is_group) optional(m, "block", env, NULL) else NULL
  if (!is.null(block)) {
    block <- check_block_label(block, where)
  }
  if (is_group && is.null(groups) && is.null(block)) {
    stop_laplace("missing_argument", "`group_lasso()` needs `groups` or `block`.", where = where)
  }
  label <- check_label(optional(m, "label", env, NULL), where)

  d <- ready_penalty_distrib(spec$law, where)
  pnames <- names(spec$params)
  params <- stats::setNames(
    vapply(
      pnames,
      function(p) if (!is.null(d) && p %in% names(d@links)) link_text(d@links[[p]]) else "",
      character(1)
    ),
    pnames
  )

  penalized_term(
    fn,
    x_res,
    label,
    distrib = d,
    hyper = hyper,
    params = params,
    domains = spec$params,
    path = path,
    candidates = candidates,
    min_ratio = min_ratio,
    standardize = standardize,
    penalty_weights = pw,
    diff = diff,
    groups = groups,
    block = block
  )
}

read_penalized_custom <- function(call, env, eq_where) {
  where <- paste0(eq_where, ", term `", expr_text(call), "`")
  sig <- c("distrib", "groups", "block", "penalty_weights", "diff", "hyper", "label")
  m <- match_term(call, sig, where)
  x_res <- read_penalized_x(m, "penalized", env, where)
  default_label <- paste0("penalized(", x_res$expr, ")")
  where <- paste0(eq_where, ", term `", default_label, "`")

  label <- check_label(optional(m, "label", env, NULL), where)
  block <- optional(m, "block", env, NULL)
  if (!is.null(block)) {
    block <- check_block_label(block, where)
    for (nm in c("distrib", "groups", "penalty_weights", "diff", "hyper")) {
      if (nm %in% names(m$named)) {
        val <- eval(m$named[[nm]], env)
        if (!is.null(val) && (nm != "diff" || !identical(val, 0))) {
          stop_laplace(
            code = "invalid_value",
            sentence = paste0("`", nm, "` cannot be given together with `block`: the distrib of the block is in `joint_penalized()`."),
            where = where,
            argument = nm
          )
        }
      }
    }
    return(penalized_term("penalized", x_res, label, block = block))
  }

  dval <- optional(m, "distrib", env, NULL)
  if (is.null(dval)) {
    stop_laplace(
      code = "missing_argument",
      sentence = "`distrib` is required when `block` is not given.",
      where = where,
      argument = "distrib"
    )
  }
  if (S7::S7_inherits(dval, copula_class)) {
    stop_laplace(
      code = "invalid_value",
      sentence = paste0("`", dval@name, "()` cannot be used in `penalized()`."),
      where = where,
      argument = "distrib"
    )
  }
  check_object(dval, distrib_class, "distrib", where, "gaussian1_distrib()")

  diff <- check_number(optional(m, "diff", env, 0), "diff", where, lower = 0, upper = 3, whole = TRUE)
  groups <- check_groups(optional(m, "groups", env, NULL), where)
  pw <- check_penalty_weights(optional(m, "penalty_weights", env, NULL), where)
  check_diff_conflicts(diff, pw, groups, where)
  if (diff > 0 && is_vector_distrib(dval)) {
    stop_laplace(
      code = "invalid_value",
      sentence = "`diff` cannot be greater than 0 with a vector distrib.",
      where = where,
      argument = "diff"
    )
  }

  if (is_vector_distrib(dval)) {
    d <- prepare_effect_vector(dval, where, what = "a coefficient")
    pinfo <- random_effect_parameters("vector", d, c("1", "2", "3"), TRUE)
    collapsed <- unique(sub("\\[.*\\]$", "[...]", names(pinfo$links)))
    new_links <- stats::setNames(character(length(collapsed)), collapsed)
    new_domains <- stats::setNames(vector("list", length(collapsed)), collapsed)
    for (nm in collapsed) {
      idx <- match(nm, sub("\\[.*\\]$", "[...]", names(pinfo$links)))
      new_links[[nm]] <- pinfo$links[[idx]]
      new_domains[[nm]] <- pinfo$domains[[idx]]
    }
    pinfo$links <- new_links
    pinfo$domains <- new_domains
  } else {
    d <- prepare_effect_univariate(dval, where, what = "a coefficient")
    if (!is.null(groups)) {
      stop_laplace(
        code = "invalid_value",
        sentence = "`groups` needs a `distrib` for several coefficients.",
        where = where,
        argument = "groups"
      )
    }
    pinfo <- random_effect_parameters("univariate", d, "x", FALSE)
  }

  hval <- optional(m, "hyper", env, NULL)
  hyper <- if (is.null(hval)) numeric(0) else check_random_hyper(hval, pinfo, where)

  if (!is_vector_distrib(d) && d@name %in% names(kink_laws)) {
    unheld <- setdiff(names(pinfo$links), names(hyper))
    if (length(unheld) > 0L) {
      stop_laplace(
        code = "invalid_value",
        sentence = paste0(
          "with `", d@name, "_distrib()`, which can set coefficients to 0, ", quoted(unheld), if (length(unheld) == 1L) " is" else " are",
          " not estimated: give ", if (length(unheld) == 1L) "its value" else "their values", " in `hyper`."
        ),
        remedy = paste0("To choose among several values use `", kink_laws[[d@name]], "(", x_res$expr, ")`."),
        where = where,
        argument = "hyper"
      )
    }
  }

  penalized_term(
    "penalized",
    x_res,
    label,
    distrib = d,
    hyper = hyper,
    params = pinfo$links,
    domains = pinfo$domains,
    level_links = pinfo$level_links,
    level_domains = pinfo$level_domains,
    penalty_weights = pw,
    diff = diff,
    groups = groups
  )
}
