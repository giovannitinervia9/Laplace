read_s <- function(call, env, eq_where) {
  where <- paste0(eq_where, ", term `", expr_text(call), "`")
  sig <- c("smoother", "by", "shared_hyper", "hyper", "label")
  m <- match_term(call, sig, where)
  if (length(m$variables) == 0L) {
    stop_laplace("missing_argument", "`s()` needs a variable.", where = where)
  }
  if (length(m$variables) > 1L) {
    v_txt <- paste(vapply(m$variables, expr_text, character(1)), collapse = ", ")
    remedy <- if (all(vapply(m$variables, is.symbol, logical(1)))) {
      paste0("Write `te(", v_txt, ")`.")
    } else {
      "Every other argument has its name: `s(age, smoother = bspline_smooth(k = 20))`."
    }
    stop_laplace(
      code = "invalid_value",
      sentence = "`s()` takes one variable only.",
      remedy = remedy,
      where = where
    )
  }
  v_expr <- m$variables[[1L]]
  is_ref <- is.call(v_expr) && is.symbol(v_expr[[1L]]) && (as.character(v_expr[[1L]]) %in% c("predictor_of", "value_of"))
  if (is_ref) {
    ref <- read_reference(v_expr, where)
    var <- ref$text
    refs <- ref$text
  } else {
    var <- column_name(v_expr, "the variable of `s()`", where)
    refs <- character(0)
  }
  by <- NULL
  if ("by" %in% names(m$named) && !is.null(m$named$by)) {
    by <- column_name(m$named$by, "`by`", where)
  }
  default_label <- if (is.null(by)) paste0("s(", var, ")") else paste0("s(", var, ", by = ", by, ")")
  where <- paste0(eq_where, ", term `", default_label, "`")

  smoother <- check_object(optional(m, "smoother", env, bspline_smooth()), smoother_class, "smoother", where, "bspline_smooth()")
  if (is_ref) {
    if (!(smoother@name %in% c("bspline_smooth", "legendre_smooth"))) {
      stop_laplace(
        code = "invalid_value",
        sentence = paste0("`", smoother@name, "()` cannot be used on `", var, "`."),
        remedy = "Use `bspline_smooth()` or `legendre_smooth()`.",
        where = where,
        argument = "smoother"
      )
    }
    if (is.null(smoother@values$lower) || is.null(smoother@values$upper)) {
      stop_laplace(
        code = "missing_argument",
        sentence = "the range of another parameter is not known from the data: give `lower` and `upper`.",
        remedy = paste0("Write `smoother = ", smoother@name, "(lower = , upper = )`."),
        where = where,
        argument = "smoother"
      )
    }
  }

  shared_hyper <- check_flag(optional(m, "shared_hyper", env, FALSE), "shared_hyper", where)
  if (shared_hyper && is.null(by)) {
    stop_laplace(
      code = "invalid_value",
      sentence = "`shared_hyper` can be TRUE only when `by` is given.",
      where = where,
      argument = "shared_hyper"
    )
  }

  label <- check_label(optional(m, "label", env, NULL), where)
  hval <- optional(m, "hyper", env, NULL)
  hyper <- if (is.null(hval)) {
    numeric(0)
  } else {
    check_smooth_hyper(
      hval,
      params = "lambda",
      by = by,
      shared_hyper = shared_hyper,
      where = where,
      vars = var,
      anisotropic = FALSE
    )
  }

  term_class(
    kind = "s",
    label = if (is.null(label)) default_label else label,
    text = default_label,
    values = list(
      variables = var,
      smooths = list(smoother),
      by = by,
      shared_hyper = shared_hyper,
      anisotropic = FALSE,
      hyper = hyper,
      params = c(lambda = ""),
      references = refs
    )
  )
}

read_te <- function(call, env, eq_where) {
  where <- paste0(eq_where, ", term `", expr_text(call), "`")
  sig <- c("smooths", "by", "shared_hyper", "anisotropic", "hyper", "label")
  m <- match_term(call, sig, where)
  if (length(m$variables) == 0L) {
    stop_laplace("missing_argument", "`te()` needs at least two variables.", where = where)
  }
  if (length(m$variables) == 1L) {
    v1 <- expr_text(m$variables[[1L]])
    stop_laplace(
      code = "invalid_value",
      sentence = "`te()` needs at least two variables.",
      remedy = paste0("Write `s(", v1, ")`."),
      where = where
    )
  }
  vars <- vapply(
    m$variables,
    function(e) column_name(e, "each variable of `te()`", where),
    character(1)
  )
  dup <- anyDuplicated(vars)
  if (dup > 0L) {
    stop_laplace(
      code = "invalid_value",
      sentence = paste0("`", vars[dup], "` appears twice in `te()`."),
      where = where
    )
  }
  by <- NULL
  if ("by" %in% names(m$named) && !is.null(m$named$by)) {
    by <- column_name(m$named$by, "`by`", where)
  }
  vars_txt <- paste(vars, collapse = ", ")
  default_label <- if (is.null(by)) paste0("te(", vars_txt, ")") else paste0("te(", vars_txt, ", by = ", by, ")")
  where <- paste0(eq_where, ", term `", default_label, "`")

  sm_val <- optional(m, "smooths", env, bspline_smooth(k = 5))
  if (S7::S7_inherits(sm_val, smoother_class)) {
    smooths_list <- rep(list(sm_val), length(vars))
  } else if (is.list(sm_val)) {
    if (length(sm_val) != length(vars)) {
      stop_laplace(
        code = "invalid_value",
        sentence = paste0(
          "`smooths` must have ", length(vars), " elements (one per variable), not ", length(sm_val), "."
        ),
        where = where,
        argument = "smooths"
      )
    }
    for (el in sm_val) {
      check_object(el, smoother_class, "smooths", where, "bspline_smooth()")
    }
    smooths_list <- sm_val
  } else {
    check_object(sm_val, smoother_class, "smooths", where, "bspline_smooth()")
  }
  names(smooths_list) <- vars

  shared_hyper <- check_flag(optional(m, "shared_hyper", env, FALSE), "shared_hyper", where)
  if (shared_hyper && is.null(by)) {
    stop_laplace(
      code = "invalid_value",
      sentence = "`shared_hyper` can be TRUE only when `by` is given.",
      where = where,
      argument = "shared_hyper"
    )
  }

  anisotropic <- check_flag(optional(m, "anisotropic", env, TRUE), "anisotropic", where)
  label <- check_label(optional(m, "label", env, NULL), where)
  params <- if (anisotropic) paste0("lambda[", vars, "]") else "lambda"

  hval <- optional(m, "hyper", env, NULL)
  hyper <- if (is.null(hval)) {
    numeric(0)
  } else {
    check_smooth_hyper(
      hval,
      params = params,
      by = by,
      shared_hyper = shared_hyper,
      where = where,
      vars = vars,
      anisotropic = anisotropic
    )
  }

  term_class(
    kind = "te",
    label = if (is.null(label)) default_label else label,
    text = default_label,
    values = list(
      variables = vars,
      smooths = smooths_list,
      by = by,
      shared_hyper = shared_hyper,
      anisotropic = anisotropic,
      hyper = hyper,
      params = stats::setNames(rep("", length(params)), params)
    )
  )
}

check_smooth_hyper <- function(hval, params, by, shared_hyper, where, vars, anisotropic) {
  vals <- check_values(hval, "hyper", where)
  allow_levels <- !is.null(by) && !shared_hyper
  for (nm in names(vals)) {
    ok <- nm %in% params
    if (!ok && allow_levels) {
      if (!anisotropic) {
        ok <- grepl("^lambda\\[[^\\],]+\\]$", nm, perl = TRUE)
      } else {
        mt <- regexec("^lambda\\[([^,\\]]+),\\s*([^\\]]+)\\]$", nm, perl = TRUE)
        parts <- regmatches(nm, mt)[[1L]]
        ok <- length(parts) == 3L && (parts[2L] %in% vars) && nzchar(trimws(parts[3L]))
      }
    }
    if (!ok) {
      unknown_name(nm, params, where, argument = "hyper")
    }
    check_domain(nm, vals[[nm]], 0, Inf, where)
  }
  vals
}
