read_break_points <- function(call, env, eq_where) {
  fn <- as.character(call[[1L]])
  where <- paste0(eq_where, ", term `", expr_text(call), "`")
  sig <- if (fn == "jump") {
    c("npsi", "psi", "subformulas", "label")
  } else {
    c("npsi", "psi", "linear", "subformulas", "label")
  }
  m <- match_term(call, sig, where)
  if (length(m$variables) == 0L) {
    stop_laplace("missing_argument", paste0("`", fn, "()` needs a variable."), where = where)
  }
  if (length(m$variables) > 1L) {
    stop_laplace("invalid_value", paste0("`", fn, "()` takes one variable only."), where = where)
  }
  var <- column_name(m$variables[[1L]], paste0("the variable of `", fn, "()`"), where)
  default_label <- paste0(fn, "(", var, ")")
  where <- paste0(eq_where, ", term `", default_label, "`")

  npsi <- check_number(optional(m, "npsi", env, 1), "npsi", where, lower = 1, whole = TRUE)
  psi <- optional(m, "psi", env, NULL)
  if (!is.null(psi)) {
    if (!is.numeric(psi) || anyNA(psi) || !all(is.finite(psi))) {
      stop_laplace("invalid_value", "`psi` must be finite numbers.", where = where, argument = "psi")
    }
    if (length(psi) != npsi) {
      stop_laplace(
        code = "invalid_value",
        sentence = paste0("`psi` must have ", format(npsi), " values, not ", length(psi), "."),
        where = where,
        argument = "psi"
      )
    }
    if (npsi > 1L && any(diff(psi) <= 0)) {
      stop_laplace("invalid_value", "`psi` must be strictly increasing.", where = where, argument = "psi")
    }
    psi <- as.double(psi)
  }

  linear <- if (fn == "jump") FALSE else check_flag(optional(m, "linear", env, TRUE), "linear", where)
  label <- check_label(optional(m, "label", env, NULL), where)

  k_seq <- seq_len(npsi)
  psi_p <- paste0("psi[", k_seq, "]")
  gamma_p <- if (fn %in% c("seg", "jseg")) paste0("gamma[", k_seq, "]") else character(0)
  delta_p <- if (fn %in% c("jump", "jseg")) paste0("delta[", k_seq, "]") else character(0)
  params <- c(psi_p, gamma_p, delta_p)

  matches <- function(nm) {
    if (nm == "psi") {
      psi_p
    } else if (nm == "gamma") {
      gamma_p
    } else if (nm == "delta") {
      delta_p
    } else if (nm %in% params) {
      nm
    } else {
      character(0)
    }
  }
  link_of <- function(p) {
    if (startsWith(p, "psi[")) {
      "position"
    } else if (startsWith(p, "gamma[")) {
      "change of slope"
    } else {
      "change of level"
    }
  }

  subformulas <- read_term_subformulas(
    optional(m, "subformulas", env, NULL),
    params,
    matches,
    link_of,
    where,
    fill = params
  )
  for (sub_eq in subformulas) {
    for (it in all_terms(sub_eq, sub_eq@parameter)) {
      if (length(it$term@values$references) > 0L) {
        stop_laplace(
          code = "invalid_value",
          sentence = paste0("`predictor_of()` and `value_of()` cannot be used in the equation of `", sub_eq@parameter, "`."),
          where = where
        )
      }
    }
  }

  term_class(
    kind = "break_points",
    label = if (is.null(label)) default_label else label,
    text = default_label,
    values = list(
      fn = fn,
      variable = var,
      npsi = npsi,
      psi = psi,
      linear = linear,
      subformulas = subformulas
    )
  )
}
