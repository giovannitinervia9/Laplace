ready_curves <- list(
  logistic3 = list(
    data = "t",
    positive = "s",
    parameters = list(
      A = "plateau",
      xm = "the t of half the plateau",
      s = "scale: the rise from 5 to 95 per cent takes 5.9 s"
    )
  ),
  logistic4 = list(
    data = "t",
    positive = "s",
    parameters = list(
      L = "level before the rise",
      A = "level after it",
      xm = "the t halfway between them",
      s = "scale"
    )
  ),
  richards5 = list(
    data = "t",
    positive = c("s", "nu"),
    parameters = list(
      L = "level before the rise",
      A = "level after it",
      xm = "inflection",
      s = "scale",
      nu = "asymmetry: 1 is the logistic, the limit 0 the Gompertz"
    )
  ),
  gompertz = list(
    data = "t",
    positive = "s",
    parameters = list(
      A = "plateau",
      xm = "inflection, where the curve is A/e",
      s = "scale"
    )
  ),
  weibull_growth = list(
    data = "t",
    positive = c("b", "h"),
    parameters = list(
      L = "value at t = 0",
      A = "plateau",
      b = "the t at which 63 per cent of the change is done",
      h = "shape"
    )
  ),
  michaelis_menten = list(
    data = "x",
    positive = "K",
    parameters = list(
      A = "plateau",
      K = "the x of half the plateau"
    )
  ),
  hill = list(
    data = "x",
    positive = c("K", "h"),
    parameters = list(
      L = "value at x = 0",
      A = "plateau",
      K = "the x halfway",
      h = "slope"
    )
  ),
  asymptotic_exponential = list(
    data = "t",
    positive = "r",
    parameters = list(
      L = "value at t = 0",
      A = "plateau",
      r = "rate"
    )
  ),
  von_bertalanffy = list(
    data = "t",
    positive = "r",
    parameters = list(
      A = "plateau",
      r = "rate",
      t0 = "the t at which the curve is 0"
    )
  ),
  biexponential = list(
    data = "t",
    positive = c("r1", "r2"),
    parameters = list(
      A1 = "first amplitude",
      r1 = "first rate",
      A2 = "second amplitude",
      r2 = "second rate"
    )
  ),
  compartment1 = list(
    data = c("D", "t"),
    positive = c("ka", "Cl", "V"),
    parameters = list(
      ka = "absorption rate",
      Cl = "clearance",
      V = "volume of distribution"
    )
  ),
  gamma_pulse = list(
    data = "t",
    positive = c("tm", "h"),
    parameters = list(
      A = "height of the peak",
      tm = "time of the peak",
      h = "shape, larger is narrower"
    )
  )
)

package_terms <- c(
  "s", "te", "random", "offset",
  "penalized", "ridge", "lasso", "enet", "scad", "mcp", "group_lasso",
  "nl", "seg", "jump", "jseg", "gas", "predictor_of", "value_of",
  names(ready_curves)
)

smoother_arguments <- c("k", "degree", "order", "diff", "lower", "upper", "period", "origin")

x_named_terms <- c(
  "s", "offset",
  "ridge", "lasso", "enet", "scad", "mcp", "group_lasso", "penalized",
  "seg", "jump", "jseg"
)

expr_text <- function(expr) {
  paste(deparse(expr, width.cutoff = 500L), collapse = " ")
}

column_name <- function(expression, what, where) {
  if (is.symbol(expression) && nzchar(as.character(expression))) {
    return(as.character(expression))
  }
  stop_laplace(
    code = "invalid_value",
    sentence = paste0(what, " must be the name of a column of the data, not `", expr_text(expression), "`."),
    remedy = "Compute it as a column of the data first.",
    where = where
  )
}

check_label <- function(x, where) {
  if (is.null(x)) {
    return(NULL)
  }
  if (!is.character(x) || length(x) != 1L || is.na(x) || !nzchar(x)) {
    stop_laplace(
      code = "invalid_value",
      sentence = "`label` must be a non-empty string.",
      where = where,
      argument = "label"
    )
  }
  x
}

optional <- function(m, name, env, default = NULL) {
  if (name %in% names(m$named)) eval(m$named[[name]], env) else default
}

match_term <- function(call, signature, where) {
  fn <- as.character(call[[1L]])
  args <- as.list(call)[-1L]
  nms <- names(args)
  if (is.null(nms)) {
    nms <- rep("", length(args))
  }
  vars <- list()
  named <- list()
  for (i in seq_along(args)) {
    nm <- nms[i]
    if (!nzchar(nm) || (nm == "x" && fn %in% x_named_terms)) {
      vars[length(vars) + 1L] <- list(args[[i]])
    } else {
      if (!(nm %in% signature)) {
        if (fn %in% c("s", "te") && nm %in% smoother_arguments) {
          target_arg <- if (fn == "s") "smoother" else "smooths"
          remedy <- paste0(
            "It belongs to the smoother: `", target_arg,
            " = bspline_smooth(", nm, " = ", expr_text(args[[i]]), ")`."
          )
        } else {
          near <- did_you_mean(nm, signature)
          if (length(signature) == 0L) {
            remedy <- paste0("`", fn, "()` takes no named arguments.")
          } else if (!is.null(near)) {
            remedy <- paste0("Did you mean `", near, "`? The arguments are ", quoted(signature), ".")
          } else {
            remedy <- paste0("The arguments are ", quoted(signature), ".")
          }
        }
        stop_laplace(
          code = "unknown_argument",
          sentence = paste0("`", nm, "` is not an argument of `", fn, "()`."),
          remedy = remedy,
          where = where,
          argument = nm
        )
      }
      if (nm %in% names(named)) {
        stop_laplace(
          code = "conflict",
          sentence = paste0("`", nm, "` is given twice in `", fn, "()`."),
          where = where,
          argument = nm
        )
      }
      named[nm] <- list(args[[i]])
    }
  }
  list(variables = vars, named = named)
}

read_term <- function(call, env, eq_where) {
  fn <- as.character(call[[1L]])
  switch(
    fn,
    offset = read_offset(call, eq_where),
    s = read_s(call, env, eq_where),
    te = read_te(call, env, eq_where),
    random = read_random(call, env, eq_where),
    penalized = ,
    ridge = ,
    lasso = ,
    enet = ,
    scad = ,
    mcp = ,
    group_lasso = read_penalized(call, env, eq_where),
    nl = read_nl(call, env, eq_where),
    seg = ,
    jump = ,
    jseg = read_break_points(call, env, eq_where),
    gas = read_gas(call, env, eq_where),
    predictor_of = ,
    value_of = read_reference_term(call, env, eq_where),
    {
      txt <- expr_text(call)
      stop_laplace(
        code = "invalid_value",
        sentence = paste0("`", txt, "` is a ready curve and cannot stand directly in an equation."),
        remedy = paste0("Write `nl(fn = ", txt, ")`."),
        where = eq_where
      )
    }
  )
}

read_offset <- function(call, eq_where) {
  where <- paste0(eq_where, ", term `", expr_text(call), "`")
  m <- match_term(call, character(0), where)
  if (length(m$variables) == 0L) {
    stop_laplace("missing_argument", "`offset()` needs a variable.", where = where)
  }
  if (length(m$variables) > 1L) {
    stop_laplace("invalid_value", "`offset()` takes one variable only.", where = where)
  }
  var <- column_name(m$variables[[1L]], "the variable of `offset()`", where)
  txt <- paste0("offset(", var, ")")
  term_class(kind = "offset", label = txt, text = txt, values = list(variable = var))
}

read_reference <- function(call, where, allow_label = FALSE, env = NULL) {
  fn <- as.character(call[[1L]])
  sig <- if (allow_label) c("parameter", "label") else "parameter"
  m <- match_term(call, sig, where)
  has_unnamed <- length(m$variables) > 0L
  has_named <- "parameter" %in% names(m$named)
  if (!has_unnamed && !has_named) {
    stop_laplace("missing_argument", paste0("`", fn, "()` needs `parameter`."), where = where, argument = "parameter")
  }
  if (length(m$variables) > 1L || (has_unnamed && has_named)) {
    stop_laplace("invalid_value", paste0("`", fn, "()` takes one `parameter` only."), where = where, argument = "parameter")
  }
  p_expr <- if (has_unnamed) m$variables[[1L]] else m$named$parameter
  pname <- parameter_name(p_expr)
  txt <- paste0(fn, "(", pname, ")")
  lbl <- if (allow_label) check_label(optional(m, "label", env), where) else NULL
  list(kind = fn, parameter = pname, text = txt, label = lbl)
}

read_reference_term <- function(call, env, eq_where) {
  where <- paste0(eq_where, ", term `", expr_text(call), "`")
  ref <- read_reference(call, where, allow_label = TRUE, env = env)
  term_class(
    kind = "reference",
    label = if (is.null(ref$label)) ref$text else ref$label,
    text = ref$text,
    values = list(references = ref$text)
  )
}

# The parameter that a name read in the equation of `path` stands for: without brackets, the copy with the same index.
resolve_reference <- function(key, path, table) {
  found <- match_parameters(key, table)
  if (length(found) > 1L && is.null(key$indices)) {
    own <- vapply(table[[path]]$indices, function(i) i[1L], character(1))
    if (identical(table[[path]]$base, "mass")) {
      own <- own[length(own)]
    }
    found <- if (length(own) > 0L) match_parameters(list(base = key$base, indices = own), table)
  }
  if (length(found) == 1L) found else NULL
}

# `equations` are named by the parameter; those of a copula, `copula:<parameter>`, are not in the table.
check_references <- function(equations, table, ordinal = FALSE) {
  deps <- stats::setNames(vector("list", length(equations)), names(equations))
  for (p in names(equations)) {
    refs <- character(0)
    for (it in all_terms(equations[[p]], p)) {
      for (txt in it$term@values$references) {
        where <- paste0("equation of `", p, "`, term `", it$term@text, "`")
        key <- parameter_key(str2lang(txt)[[2L]])
        r <- resolve_reference(key, p, table)
        if (is.null(r)) {
          unknown_name(key_text(key), setdiff(names(table), held_names(table)), where)
        }
        if (ordinal) {
          # `mu`, one for each comparison, is the only parameter
          stop_laplace("invalid_value", "with an ordered response the equation of `mu` cannot read `mu`.", where = where)
        }
        if (!is.null(table[[r]]$held)) {
          stop_laplace(
            code = "invalid_value",
            sentence = paste0("`", r, "` is held at a fixed value, so a term cannot use it as a variable."),
            where = where
          )
        }
        if (table[[r]]$free && startsWith(txt, "value_of(")) {
          stop_laplace(
            code = "invalid_value",
            sentence = paste0("`", r, "` has no link: its value and its linear predictor are the same."),
            remedy = paste0("Write `predictor_of(parameter = ", r, ")`."),
            where = where
          )
        }
        refs <- c(refs, r)
      }
    }
    deps[[p]] <- unique(refs)
  }

  visited <- character(0)
  visit <- function(u, stack) {
    for (v in deps[[u]]) {
      if (v %in% stack) {
        idx <- match(v, stack)
        cyc <- c(stack[idx:length(stack)], v)
        sentence <- if (length(cyc) == 2L) {
          paste0("`", cyc[1L], "` depends on itself.")
        } else {
          paste0("`", cyc[1L], "` depends on itself: it uses ", paste0("`", cyc[-1L], "`", collapse = ", which uses "), ".")
        }
        stop_laplace("conflict", sentence, where = paste0("equation of `", cyc[1L], "`"))
      }
      if (!(v %in% visited)) {
        visit(v, c(stack, v))
      }
    }
    visited <<- c(visited, u)
  }

  for (p in names(equations)) {
    if (!(p %in% visited)) {
      visit(p, p)
    }
  }
  invisible(NULL)
}
