#' Stationary initial state for a GAS recursion
#'
#' Builds an initialization object that sets the initial state deviation of a `gas()` score-driven recursion to
#' \eqn{z_1 = 0}, so the parameter at the first observation equals its linear predictor.
#' It is passed to `init` of `gas()` inside a formula of \code{\link{laplace_model}}, and is refused by
#' \code{\link{hidden_markov_distrib}}.
#'
#' @return A `laplace_init` object.
#' @seealso \code{\link{estimated_init}}, \code{\link{given_init}}, \code{\link{uniform_init}}, \code{\link{gas}},
#'   \code{\link{laplace_model}}
#' @examples
#' stationary_init()
#' @export
stationary_init <- function() {
  exact_arguments("stationary_init")
  init_class(name = "stationary_init", values = list())
}

#' Uniform initial probabilities for a hidden Markov chain
#'
#' Builds an initialization object that sets every initial state probability to \eqn{1 / K} for a \eqn{K}-state hidden
#' Markov chain.
#' It is passed to `init` of \code{\link{hidden_markov_distrib}}, and is refused by `gas()`.
#'
#' @return A `laplace_init` object.
#' @seealso \code{\link{estimated_init}}, \code{\link{hidden_markov_distrib}}, \code{\link{stationary_init}},
#'   \code{\link{laplace_model}}
#' @examples
#' uniform_init()
#' @export
uniform_init <- function() {
  exact_arguments("uniform_init")
  init_class(name = "uniform_init", values = list())
}

#' Estimated initial state or probabilities
#'
#' Builds an initialization object that estimates the initial state of a `gas()` recursion or the initial state
#' probabilities of \code{\link{hidden_markov_distrib}}.
#' It is passed to the `init` argument of `gas()` or \code{\link{hidden_markov_distrib}}.
#'
#' In `gas()`, `formula` is the equation of the first level \eqn{h_1} of each series, on the scale of the parameter's
#' link. It is evaluated at the first row of the series, and the intercept of the parameter's equation is added at every
#' step of the recursion.
#' With `random(1 | id)`, where `id` is also the `by` of `gas()`, each series has a first level of its own, and the
#' standard deviation of these levels is estimated.
#' The coefficients are called `mu:gas():init:(Intercept)`, `mu:gas():init:x` and so on, for a `gas()` in the equation
#' of `mu`.
#' In \code{\link{hidden_markov_distrib}}, `formula` must be `~ 1`, estimating the initial state probabilities
#' \eqn{\pi_1, \dots, \pi_K} via the log-ratios \eqn{\log(\pi_k / \pi_K)} relative to the last state \eqn{K}; this
#' requires at least two series.
#'
#' @param formula A one-sided formula for the initial state, or `~ 1` (the default) for a constant. For `gas()` it takes
#'   explanatory variables, \code{\link{random}} and penalized terms such as \code{\link{lasso}}, while other terms such as
#'   \code{\link{s}} are refused. For \code{\link{hidden_markov_distrib}} only `~ 1` is accepted.
#'
#' @return A `laplace_init` object.
#' @seealso \code{\link{stationary_init}}, \code{\link{given_init}}, \code{\link{uniform_init}},
#'   \code{\link{hidden_markov_distrib}}, \code{\link{gas}}
#' @examples
#' estimated_init()
#' estimated_init(formula = ~ 1 + treatment)
#' estimated_init(formula = ~ 1 + treatment + random(1 | id))
#' @export
estimated_init <- function(formula = ~ 1) {
  exact_arguments("estimated_init")
  where <- "`estimated_init()`"
  if (!inherits(formula, "formula") || length(formula) != 2L) {
    stop_laplace(
      code = "invalid_value",
      sentence = "`formula` must be a one-sided formula.",
      remedy = "Write `~ 1`.",
      where = where,
      argument = "formula"
    )
  }
  read_start(formula, where)
  init_class(name = "estimated_init", values = list(formula = formula))
}

# The equation of the first level of a gas().
read_start <- function(formula, where) {
  eq <- read_equation(
    stats::as.formula(call("~", quote(init), formula[[2L]]), env = environment(formula)), parameter = "init", link = "", where = where
  )
  for (tm in eq@terms) {
    if (!(tm@kind %in% c("random", "penalized"))) {
      stop_laplace(
        "invalid_value", paste0("`", tm@text, "` cannot be used in `estimated_init()`."),
        "It takes explanatory variables, `random()` and penalized terms such as `lasso()`.", where, "formula"
      )
    }
  }
  eq
}

#' Given initial state for a GAS recursion
#'
#' Builds an initialization object that fixes the initial state \eqn{z_1} of a `gas()` score-driven recursion on the
#' parameter's link scale to a constant or, for a column name, to that column's value in the first row of each series.
#'
#' The intercept of the parameter's equation is moved inside the recursion step at every row.
#' It is passed to `init` of `gas()` inside a formula of \code{\link{laplace_model}}, and is refused by
#' \code{\link{hidden_markov_distrib}}.
#'
#' @param value A single finite numeric literal (including a signed number such as `-1`) or the unquoted name of a column
#'   in the data.
#'
#' @return A `laplace_init` object.
#' @seealso \code{\link{stationary_init}}, \code{\link{estimated_init}}, \code{\link{uniform_init}}, \code{\link{gas}},
#'   \code{\link{laplace_model}}
#' @examples
#' given_init(value = 0)
#' given_init(value = h0)
#' @export
given_init <- function(value) {
  exact_arguments("given_init")
  where <- "`given_init()`"
  if (missing(value)) {
    stop_laplace("missing_argument", "`value` is required.", where = where, argument = "value")
  }
  expr <- substitute(value)
  env <- parent.frame()
  if (is.symbol(expr) && nzchar(as.character(expr))) {
    val <- list(expression = expr, environment = env)
  } else {
    is_signed_num <- is.call(expr) &&
      length(expr) == 2L &&
      (identical(expr[[1L]], quote(`-`)) || identical(expr[[1L]], quote(`+`))) &&
      is.numeric(expr[[2L]])
    if (is.numeric(expr) || is_signed_num) {
      val <- check_number(eval(expr, env), "value", where)
    } else {
      stop_laplace(
        code = "invalid_value",
        sentence = paste0("`value` must be a finite number or the name of a column, not `", expr_text(expr), "`."),
        where = where,
        argument = "value"
      )
    }
  }
  init_class(name = "given_init", values = list(value = val))
}

read_gas <- function(call, env, eq_where) {
  where <- paste0(eq_where, ", term `", expr_text(call), "`")
  sig <- c("p", "q", "by", "time", "scaling", "p_cross", "q_cross", "init", "subformulas", "links", "label")
  m <- match_term(call, sig, where)
  if (length(m$variables) > 0L) {
    stop_laplace("invalid_value", "every argument of `gas()` has its name.", where = where)
  }
  default_label <- "gas()"
  where <- paste0(eq_where, ", term `gas()`")

  p <- check_number(optional(m, "p", env, 1), "p", where, lower = 1, upper = 4, whole = TRUE)
  q <- check_number(optional(m, "q", env, 1), "q", where, lower = 1, upper = 4, whole = TRUE)
  by <- if ("by" %in% names(m$named) && !is.null(m$named$by)) column_name(m$named$by, "`by`", where) else NULL
  time <- if ("time" %in% names(m$named) && !is.null(m$named$time)) column_name(m$named$time, "`time`", where) else NULL
  scaling <- check_number(optional(m, "scaling", env, 0), "scaling", where)

  p_cross <- check_gas_cross(optional(m, "p_cross", env, NULL), "p_cross", where)
  q_cross <- check_gas_cross(optional(m, "q_cross", env, NULL), "q_cross", where)
  init <- check_object(optional(m, "init", env, stationary_init()), init_class, "init", where, "stationary_init()")
  if (init@name == "uniform_init") {
    stop_laplace("invalid_value", "`uniform_init()` is for `hidden_markov_distrib()`.", where = where, argument = "init")
  }
  label <- check_label(optional(m, "label", env, NULL), where)

  kappa_own <- paste0("kappa[", seq_len(p), "]")
  kappa_cross <- unlist(
    lapply(names(p_cross), function(nm) paste0("kappa[", nm, ", ", seq_len(p_cross[[nm]]), "]")),
    use.names = FALSE
  )
  kappa_p <- c(kappa_own, kappa_cross)

  xi_own <- paste0("xi[", seq_len(q), "]")
  xi_cross <- unlist(
    lapply(names(q_cross), function(nm) paste0("xi[", nm, ", ", seq_len(q_cross[[nm]]), "]")),
    use.names = FALSE
  )
  xi_p <- c(xi_own, xi_cross)

  base_params <- c(kappa_p, xi_p)
  all_allowed <- c(base_params, "omega")
  norm_base <- gsub(" ", "", base_params, fixed = TRUE)
  norm_allowed <- gsub(" ", "", all_allowed, fixed = TRUE)

  links_val <- optional(m, "links", env, NULL)
  links_map <- check_links(links_val, function(nm) base_params[norm_base == nm], base_params, where)

  matches <- function(nm) {
    if (nm == "kappa") {
      kappa_own
    } else if (nm == "xi") {
      xi_own
    } else {
      all_allowed[norm_allowed == nm]
    }
  }
  link_of <- function(pname) {
    if (pname == "omega") {
      "effect on the next value of gas()"
    } else if (pname %in% names(links_map)) {
      link_text(links_map[[pname]])
    } else {
      "identity link"
    }
  }

  subformulas <- read_term_subformulas(
    optional(m, "subformulas", env, NULL),
    all_allowed,
    matches,
    link_of,
    where,
    fill = base_params
  )
  if ("omega" %in% names(subformulas)) {
    om <- subformulas[["omega"]]
    if ("(Intercept)" %in% om@columns) {
      stop_laplace(
        code = "invalid_value",
        sentence = "the equation of `omega` cannot have an intercept: write `omega ~ 0 + x`.",
        where = where,
        argument = "subformulas"
      )
    }
    if (length(om@terms) > 0L) {
      stop_laplace(
        code = "not_available",
        sentence = paste0("`", om@terms[[1L]]@label, "` cannot be in the equation of `omega` of `gas()`."),
        remedy = "That equation takes only explanatory variables: `omega ~ 0 + z`.",
        where = where,
        argument = "subformulas"
      )
    }
    if (length(om@columns) == 0L) {
      stop_laplace(
        code = "invalid_value",
        sentence = "the equation of `omega` must have at least one explanatory variable.",
        where = where,
        argument = "subformulas"
      )
    }
  }

  # after the coefficients of the recursion, as an equation of its own
  if (init@name == "estimated_init") {
    subformulas$init <- read_start(init@values$formula, paste0(where, ", `estimated_init()`"))
  }

  if (!is.null(links_val)) {
    if (p != 1 || q != 1 || length(p_cross) > 0L || length(q_cross) > 0L || ("omega" %in% names(subformulas))) {
      stop_laplace(
        code = "invalid_value",
        sentence = "`links` can be given only with `p = 1`, `q = 1`, no `p_cross`, no `q_cross` and no `omega`.",
        where = where,
        argument = "links"
      )
    }
  }

  term_class(
    kind = "gas",
    label = if (is.null(label)) default_label else label,
    text = default_label,
    values = list(
      p = p,
      q = q,
      by = by,
      time = time,
      scaling = scaling,
      p_cross = p_cross,
      q_cross = q_cross,
      init = init,
      links = links_map,
      subformulas = subformulas
    )
  )
}

# The scale of the coefficients of the past levels: the library keeps a level stationary, atanh for one lag and partial
# autocorrelations for more, unless the level comes back to itself through others.
partial_scale <- "partial autocorrelation scale"
with_scales_of_levels <- function(m) {
  gas <- list()
  for (p in names(m@equations)) {
    for (tm in m@equations[[p]]@terms) if (tm@kind == "gas") gas[[p]] <- tm@values
  }
  in_circle <- function(p) {
    reached <- character(0)
    new <- names(gas[[p]]$q_cross)
    while (length(new) > 0L) {
      reached <- c(reached, new)
      new <- setdiff(unlist(lapply(new, function(nm) names(gas[[nm]]$q_cross))), reached)
    }
    p %in% reached
  }
  for (p in names(gas)) {
    if (in_circle(p)) next
    text <- if (gas[[p]]$q == 1) "atanh link" else partial_scale
    m@equations[[p]]@terms <- lapply(m@equations[[p]]@terms, function(tm) {
      if (tm@kind == "gas") {
        for (nm in paste0("xi[", seq_len(tm@values$q), "]")) {
          if (tm@values$subformulas[[nm]]@link == "identity link") tm@values$subformulas[[nm]]@link <- text
        }
      }
      tm
    })
  }
  m
}

# The coefficients of the levels of the past from their partial autocorrelations on the atanh scale.
stationary_coefficients <- function(a) {
  out <- numeric(0)
  for (r in tanh(a)) out <- c(out - r * rev(out), r)
  out
}

check_gas_cross <- function(val, argument, where) {
  if (is.null(val)) {
    return(numeric(0))
  }
  vals <- check_values(val, argument, where)
  for (nm in names(vals)) {
    vals[[nm]] <- check_number(vals[[nm]], paste0(argument, "[\"", nm, "\"]"), where, lower = 1, upper = 4, whole = TRUE)
  }
  vals
}

check_gas_cross_names <- function(cross, argument, lag_arg, param, all_params, held, gas_params, where) {
  for (nm in names(cross)) {
    if (!(nm %in% all_params)) {
      unknown_name(nm, setdiff(all_params, c(held, param)), where, argument = argument)
    }
    if (nm == param) {
      stop_laplace(
        code = "invalid_value",
        sentence = paste0("`", param, "` cannot be in the `", argument, "` of its own `gas()`: its lags are `", lag_arg, "`."),
        where = where,
        argument = argument
      )
    }
    if (nm %in% held) {
      stop_laplace(
        code = "invalid_value",
        sentence = paste0("`", nm, "` is held and cannot be in `", argument, "`."),
        where = where,
        argument = argument
      )
    }
    if (!is.null(gas_params) && !(nm %in% gas_params)) {
      stop_laplace(
        code = "invalid_value",
        sentence = paste0("`", nm, "` has no `gas()` term, so it cannot be in `", argument, "`."),
        where = where,
        argument = argument
      )
    }
  }
  invisible(NULL)
}

check_recursions <- function(equations, all_params, held) {
  gas_eqs <- list()
  for (eq in equations) {
    for (tm in eq@terms) {
      if (tm@kind == "gas") {
        gas_eqs[[eq@parameter]] <- tm
      }
    }
  }
  if (length(gas_eqs) == 0L) {
    return(invisible(NULL))
  }

  for (p in names(gas_eqs)) {
    g <- gas_eqs[[p]]
    where <- paste0("equation of `", p, "`, term `", g@text, "`")
    check_gas_cross_names(g@values$p_cross, "p_cross", "p", p, all_params, held, NULL, where)
    check_gas_cross_names(g@values$q_cross, "q_cross", "q", p, all_params, held, names(gas_eqs), where)
  }

  if (length(gas_eqs) > 1L) {
    p1 <- names(gas_eqs)[1L]
    g1 <- gas_eqs[[1L]]
    for (p2 in names(gas_eqs)[-1L]) {
      g2 <- gas_eqs[[p2]]
      for (fld in c("by", "time", "scaling", "init")) {
        v1 <- if (fld == "init") call_text(g1@values$init) else g1@values[[fld]]
        v2 <- if (fld == "init") call_text(g2@values$init) else g2@values[[fld]]
        if (!identical(v1, v2)) {
          stop_laplace(
            code = "conflict",
            sentence = paste0("the `gas()` of `", p1, "` and of `", p2, "` have a different `", fld, "`."),
            where = paste0("equation of `", p2, "`")
          )
        }
      }
    }
    for (p in names(gas_eqs)) {
      if (length(gas_eqs[[p]]@values$links) > 0L) {
        stop_laplace(
          code = "invalid_value",
          sentence = "`links` cannot be given when more than one parameter has a `gas()`.",
          where = paste0("equation of `", p, "`"),
          argument = "links"
        )
      }
    }
  }
  invisible(NULL)
}
