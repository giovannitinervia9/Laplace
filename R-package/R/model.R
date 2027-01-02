#' Describe a distributional regression model
#'
#' Builds a checked description of a distributional regression model in which each parameter of the response distrib has
#' its own equation.
#' The resulting model object does not hold data and can be inspected, updated with \code{\link{update.laplace_model}},
#' or passed to \code{\link{laplace}}.
#'
#' In distributional regression, every parameter of the response distrib can depend on explanatory variables through a
#' structured additive predictor on the scale of its link (Rigby and Stasinopoulos, 2005; Klein et al., 2015; Kneib,
#' Silbersdorff and Säfken, 2023). In `formula`, each two-sided formula gives the equation of a parameter on the scale of
#' its link.
#' A parameter without a formula has an intercept only.
#' A parameter that exists several times (for each response, component, state, or comparison) has its index in brackets,
#' such as `mu[2]`.
#' A left side without brackets sets the equation of every copy, each with its own coefficients, and a formula with
#' brackets replaces it for that copy.
#' An empty index stands for all indices in that position, as in `transition[1, ]`.
#'
#' @section Linear part:
#' The linear part follows R's formula rules: `+`, `:`, `*`, `^`, `I()`, and `poly()`.
#' An intercept is included unless removed with `0 +` or `- 1`.
#' Three rules apply when the data are read:
#' - A column that is a linear combination of columns before it, such as an empty cell of `a * b`, is left out as in
#'   [stats::lm()], with a message, unless its coefficient is in `fixed` or `shared`.
#' - A term that reads the whole column, such as `I(x / max(x))`, is an error, because it would give other values on
#'   new rows; compute it in the data instead, while `poly()`, `scale()`, and `splines::ns()` keep what they learned.
#' - A linear column that lies in the unpenalized null space of a smooth (for non-periodic smooths, the polynomials of
#'   degree below `order` or `diff`) is an error, so with `s(age)` (default `order = 2`) both `age` and `I(2 * age)` are
#'   refused.
#'
#' @section Terms of a formula:
#' A right-hand side can combine linear terms with these package terms:
#' - \code{\link{s}}: smooth term of one variable.
#' - \code{\link{te}}: tensor-product smooth of two or more variables.
#' - \code{\link{random}}: random effects of a grouping variable.
#' - \code{\link{penalized}}: penalized coefficients with a chosen distrib.
#' - \code{\link{ridge}}: ridge penalty on coefficients.
#' - \code{\link{lasso}}: lasso penalty on coefficients.
#' - \code{\link{enet}}: elastic net penalty on coefficients.
#' - \code{\link{scad}}: SCAD penalty on coefficients.
#' - \code{\link{mcp}}: MCP penalty on coefficients.
#' - \code{\link{group_lasso}}: group lasso penalty on groups of coefficients.
#' - \code{\link{nl}}: nonlinear term from a formula or a ready curve.
#' - \code{\link{seg}}: continuous piecewise linear term with break-points.
#' - \code{\link{jump}}: piecewise constant function with jumps at break-points.
#' - \code{\link{jseg}}: piecewise linear term with jumps at break-points.
#' - \code{\link{gas}}: generalized autoregressive score recursion over time.
#' - \code{\link{offset}}: column added to the predictor with coefficient 1.
#' - \code{\link{predictor_of}}: linear predictor of another parameter of the distrib.
#' - \code{\link{value_of}}: value of another parameter of the distrib on its natural scale.
#'
#' @param response An unquoted column name for one response, `c(y1, y2)` for several responses, or a response object
#'   built by \code{\link{exact_response}}, \code{\link{right_censored_response}}, \code{\link{left_censored_response}},
#'   \code{\link{interval_censored_response}}, \code{\link{box_cox_response}}, or
#'   \code{\link{yeo_johnson_response}}. `cbind()` and other expressions are
#'   refused. With \code{\link{gaussian_copula}}, `c()` can also contain censored responses, as in
#'   `c(cost, right_censored_response(time = time, event = died))`. Such a response has the name of its first column,
#'   so that its parameters are `mu[time]` and `sigma[time]`, and it cannot have `entry` or `exit`.
#' @param distrib A distrib (listed by \code{\link{available_distribs}} or built by \code{\link{fixed_distrib}},
#'   \code{\link{transformed_distrib}}, \code{\link{truncated_distrib}}, \code{\link{inflated_distrib}},
#'   \code{\link{adjusted_distrib}}, \code{\link{mixture_distrib}}, \code{\link{hidden_markov_distrib}}, or
#'   \code{\link{ordinal_distrib}}), or a copula from \code{\link{gaussian_copula}} or \code{\link{student_t_copula}}
#'   with `margins`. The distrib must be for as many responses as `response` has. A copula must have one margin for each
#'   response.
#' @param formula A non-empty list of two-sided formulas, one per parameter to model, where the left side names a
#'   parameter of `distrib` (or `exponent` for \code{\link{box_cox_response}} and \code{\link{yeo_johnson_response}}) and the right side is written on the link
#'   scale. A formula outside a list, a parameter that the distrib does not have or that is held, two formulas for the
#'   same parameter, a link on the left side such as `log(sigma)`, and parameters of a copula are refused. The reference
#'   category of \code{\link{multinomial_distrib}} and \code{\link{dirichlet_distrib}} has no formula.
#'   \code{\link{predictor_of}} and \code{\link{value_of}} cannot form a cycle.
#' @param blocks An object from \code{\link{joint_random}} or \code{\link{joint_penalized}}, or a list of them,
#'   specifying the joint law on blocks of terms, or `NULL`. If `NULL`, \code{\link{gaussian_copula}} is used for blocks
#'   of `random()` terms. Every entry must be the block of terms in `formula`, with \code{\link{joint_random}} for
#'   `random()` terms and \code{\link{joint_penalized}} for `penalized()` terms. A block of `group_lasso()` terms has no
#'   entry.
#' @param shared A list of character vectors naming quantities from \code{\link{coefficient_names}} that are constrained
#'   to be equal, or `NULL`. A name without a parameter index applies to all copies of that parameter. Each vector needs
#'   at least two names of the same kind, and a name can be in one vector only. The names of two `s()`
#'   terms, such as `c("mu:s(x)", "sigma:s(z)")`, give one curve, with one smoothing parameter, also when their variables
#'   differ. Names of `gas()` coefficients, single
#'   single numbers of a matrix whose numbers are estimated together, such as `cor[a, b]`, and quantities held at different values are refused.
#' @param fixed A named numeric vector (or named list of single finite numbers) holding coefficients on the link scale or
#'   hyperparameters (parameters of the penalties) on their natural scale, or `NULL`. Parameters of `distrib`
#'   are held with \code{\link{fixed_distrib}}. Names that the model does not have, names of whole equations or terms,
#'   single numbered coordinates of a matrix, and values outside the domain are refused.
#' @param contrasts A named list of contrast functions or matrices keyed by factor name, such as `list(sex = contr.sum)`,
#'   or `NULL`. If `NULL`, treatment contrasts (`stats::contr.treatment`) are used regardless of `options("contrasts")`.
#'
#' @return A `laplace_model` object.
#' @references
#' Rigby, R. A. and Stasinopoulos, D. M. (2005). Generalized additive models for location, scale and shape. *Journal of
#' the Royal Statistical Society Series C: Applied Statistics*, 54(3), 507--554. \doi{10.1111/j.1467-9876.2005.00510.x}
#'
#' Klein, N., Kneib, T., Lang, S. and Sohn, A. (2015). Bayesian structured additive distributional regression with an
#' application to regional income inequality in Germany. *The Annals of Applied Statistics*, 9(2), 1024--1052.
#' \doi{10.1214/15-aoas823}
#'
#' Kneib, T., Silbersdorff, A. and Säfken, B. (2023). Rage against the mean -- a review of distributional regression
#' approaches. *Econometrics and Statistics*, 26, 99--123. \doi{10.1016/j.ecosta.2021.07.006}
#' @seealso \code{\link{update.laplace_model}}, \code{\link{coefficient_names}}, \code{\link{available_distribs}},
#'   \code{\link{check_model}}, \code{\link{laplace}}
#' @examples
#' laplace_model(
#'   response = y,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 1 + x, sigma ~ 1 + z)
#' )
#'
#' laplace_model(
#'   response = events,
#'   distrib = binomial_distrib(size = trials),
#'   formula = list(mu ~ 1 + x)
#' )
#'
#' laplace_model(
#'   response = y,
#'   distrib = fixed_distrib(distrib = student_t1_distrib(), values = c(nu = 5)),
#'   formula = list(mu ~ 1 + x)
#' )
#'
#' laplace_model(
#'   response = right_censored_response(time = time, event = died),
#'   distrib = weibull_distrib(),
#'   formula = list(m ~ 1 + age)
#' )
#'
#' laplace_model(
#'   response = count,
#'   distrib = mixture_distrib(distrib = poisson_distrib(), components = 2),
#'   formula = list(mu ~ 1 + x, weight[1] ~ 1 + z)
#' )
#'
#' laplace_model(
#'   response = c(cost, stay),
#'   distrib = gaussian_copula(margins = list(gaussian1_distrib(), gamma1_distrib())),
#'   formula = list(mu ~ 1 + age)
#' )
#'
#' laplace_model(
#'   response = y,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 1 + x + z, sigma ~ 1 + x),
#'   shared = list(c("mu:x", "sigma:x")),
#'   fixed = c("mu:z" = 1)
#' )
#' @export
laplace_model <- function(response, distrib, formula, blocks = NULL, shared = NULL, fixed = NULL, contrasts = NULL) {
  exact_arguments("laplace_model")
  where <- "`laplace_model()`"

  if (missing(response)) {
    stop_laplace("missing_argument", "`response` is required.", where = where, argument = "response")
  }
  resp <- read_response(substitute(response), parent.frame(), where)

  if (missing(distrib)) {
    stop_laplace("missing_argument", "`distrib` is required.", where = where, argument = "distrib")
  }
  check_model_distrib(distrib, substitute(distrib), where)
  check_distrib_of_response(distrib, resp, where)

  if (missing(formula)) {
    stop_laplace("missing_argument", "`formula` is required.", where = where, argument = "formula")
  }
  check_model_formula(formula, where)

  build_model(resp, distrib, formula, blocks, shared, fixed, contrasts, where)
}

build_model <- function(resp, distrib, formula, blocks, shared, fixed, contrasts, where) {
  contrasts <- check_model_contrasts(contrasts, where)

  table <- response_parameters(resp, distrib)
  if (distrib@name == "ordinal") {
    table <- add_comparisons(table, distrib, formula)
  }
  equations <- read_model_equations(formula, distrib, table, where)
  if (distrib@name == "ordinal") {
    check_parallel_columns(distrib, equations)
  }
  copula_table <- list()
  copula_eqs <- list()
  if (S7::S7_inherits(distrib, copula_class)) {
    copula_table <- copula_parameters(distrib, response_columns(resp))
    copula_eqs <- read_copula_equations(distrib, copula_table, table)
  }
  every_equation <- c(
    equations,
    stats::setNames(copula_eqs, paste0("copula:", names(copula_eqs), recycle0 = TRUE))
  )

  check_references(every_equation, table, ordinal = distrib@name == "ordinal")
  check_recursions(equations, names(table), held_names(table))
  resolved_blocks <- resolve_blocks(every_equation, blocks, parameter_candidates(table))

  m <- with_scales_of_levels(model_class(
    response = resp,
    distrib = distrib,
    formula = formula,
    parameters = table,
    equations = equations,
    copula_parameters = copula_table,
    copula_equations = copula_eqs,
    blocks = resolved_blocks,
    contrasts = contrasts,
    given_blocks = blocks,
    shared = shared,
    fixed = fixed
  ))
  apply_shared_and_fixed(m, shared, fixed, where)
}

#' Update a model
#'
#' Builds a model again by replacing selected arguments of a \code{\link{laplace_model}} object.
#'
#' @section Usage:
#' ```r
#' update(object, ...)
#' ```
#'
#' @param object A model built by \code{\link{laplace_model}}.
#' @param ... Named arguments of \code{\link{laplace_model}} to replace in `object`. A formula in `formula` replaces the
#'   existing formula that has the same left side, while formulas for other parameters remain and new ones are added; every
#'   other argument replaces the stored value, and `NULL` removes `blocks`, `shared`, `fixed`, or `contrasts`.
#'
#' @return A `laplace_model` object.
#' @seealso \code{\link{laplace_model}}, \code{\link{coefficient_names}}, \code{\link{check_model}},
#'   \code{\link{laplace}}
#' @examples
#' m <- laplace_model(
#'   response = y,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 1 + x, sigma ~ 1 + z)
#' )
#' update(object = m, formula = list(sigma ~ 1))
#' @name update.laplace_model
#' @importFrom stats update
NULL

S7::method(update, model_class) <- function(object, ...) {
  where <- "`update()`"
  written <- as.list(substitute(list(...)))[-1L]
  allowed <- names(formals(laplace_model))
  if (length(written) > 0L && (is.null(names(written)) || !all(nzchar(names(written))))) {
    stop_laplace("invalid_value", "every argument needs its name.", "Write `update(m, formula = list(mu ~ 1 + x))`.", where)
  }
  refuse_unknown_arguments(names(written), allowed, "update")
  new <- list(
    distrib = object@distrib, formula = object@formula, blocks = object@given_blocks, shared = object@shared,
    fixed = object@fixed, contrasts = object@contrasts
  )
  env <- parent.frame()
  resp <- if ("response" %in% names(written)) read_response(written$response, env, where) else object@response
  for (nm in setdiff(names(written), "response")) {
    value <- eval(written[[nm]], env)
    if (nm == "formula") {
      check_model_formula(value, where)
      value <- replace_formulas(new$formula, value)
    }
    new[nm] <- list(value)
  }
  check_model_distrib(new$distrib, written$distrib, where)
  check_distrib_of_response(new$distrib, resp, where)
  build_model(resp, new$distrib, new$formula, new$blocks, new$shared, new$fixed, new$contrasts, where)
}

replace_formulas <- function(old, new) {
  left <- function(f) if (inherits(f, "formula") && length(f) == 3L) parameter_name(f[[2L]]) else ""
  old[vapply(old, left, character(1)) %in% vapply(new, left, character(1))] <- NULL
  c(old, new)
}

check_model_distrib <- function(distrib, dist_expr, where) {
  if (!S7::S7_inherits(distrib, distrib_class) && !S7::S7_inherits(distrib, copula_class)) {
    if (is.function(distrib)) {
      typed <- if (is.symbol(dist_expr)) paste0(as.character(dist_expr), "()") else "gaussian1_distrib()"
      stop_laplace(
        code = "invalid_value",
        sentence = "`distrib` must be an object made by a function such as `gaussian1_distrib()`.",
        remedy = paste0("The parentheses are missing: write `", typed, "`."),
        where = where,
        argument = "distrib"
      )
    }
    check_object(distrib, distrib_class, "distrib", where, "gaussian1_distrib()")
  }
  invisible(distrib)
}

check_distrib_of_response <- function(distrib, response, where) {
  refuse <- function(sentence, remedy = NULL) {
    stop_laplace("invalid_value", sentence, remedy, where = where, argument = "distrib")
  }
  columns <- response_columns(response)
  if (has_several_responses(distrib)) {
    if (is.null(columns)) {
      refuse(paste0("`", distrib@name, "` needs several responses."), "Write `response = c(y1, y2)`.")
    }
    check_vector_columns(distrib, columns)
    if (any(names(response_roles(response)) != "y") && distrib@name != "gaussian_copula") {
      refuse(
        paste0("`", distrib@name, "` cannot have a censored response inside `c()`."),
        "Use `gaussian_copula(margins = list(...))`, with `gaussian1_distrib()` in `margins` for Gaussian responses."
      )
    }
  } else if (!is.null(columns)) {
    refuse(
      paste0("`", base_law(distrib)@name, "` has one response, and `response` has ", length(columns), " columns."),
      paste(
        "Join a distrib for each column with `gaussian_copula(margins = list(...))`, or use a vector distrib such as",
        "`mvgaussian1_distrib()`."
      )
    )
  } else if (distrib@name == "ordinal" && response@name != "column") {
    refuse(paste0("`ordinal` needs a column with the categories, not `", response@name, "()`."))
  }
}

check_model_formula <- function(formula, where) {
  if (inherits(formula, "formula")) {
    stop_laplace(
      code = "invalid_value",
      sentence = "`formula` must be a list of formulas.",
      remedy = "Write `formula = list(mu ~ 1)`.",
      where = where,
      argument = "formula"
    )
  }
  if (!is.list(formula) || length(formula) == 0L) {
    stop_laplace(
      code = "invalid_value",
      sentence = "`formula` must be a non-empty list of formulas.",
      remedy = "Write `formula = list(mu ~ 1)`.",
      where = where,
      argument = "formula"
    )
  }
  invisible(formula)
}

check_model_contrasts <- function(contrasts, where) {
  if (is.null(contrasts)) {
    return(list())
  }
  bad <- !is.list(contrasts) ||
    (length(contrasts) > 0L && (is.null(names(contrasts)) || anyNA(names(contrasts)) || any(!nzchar(names(contrasts)))))
  if (bad) {
    stop_laplace(
      code = "invalid_value",
      sentence = "`contrasts` must be a named list.",
      where = where,
      argument = "contrasts"
    )
  }
  contrasts
}

read_model_equations <- function(formula, distrib, table, where) {
  for (f in formula) {
    if (!inherits(f, "formula") || length(f) != 3L) {
      stop_laplace(
        code = "invalid_value",
        sentence = "each element of `formula` must be a two-sided formula.",
        remedy = "Write `mu ~ 1 + x`.",
        where = where,
        argument = "formula"
      )
    }
    check_left_side(f[[2L]], distrib, table, where)
  }
  assigned <- assign_equations(formula, table, where, "formula")
  equations <- read_assigned_equations(assigned, table, "", main = TRUE)
  check_term_labels(equations, table, "")
  equations
}

read_copula_equations <- function(copula, copula_table, table) {
  where <- paste0("`", copula@name, "()`, parameters of the copula")
  assigned <- assign_equations(copula@subformulas, copula_table, where, "subformulas")
  equations <- read_assigned_equations(assigned, copula_table, "copula:", main = FALSE)
  check_term_labels(equations, c(table, copula_table), "copula:")
  equations
}

# An equation for each parameter that is not held: a formula that stands for several is read once for each.
read_assigned_equations <- function(assigned, table, prefix, main) {
  estimated <- setdiff(names(table), held_names(table))
  equations <- lapply(
    estimated,
    function(p) {
      f <- if (is.null(assigned[[p]])) stats::as.formula("y ~ 1", env = baseenv()) else assigned[[p]]
      read_equation(
        f,
        parameter = p,
        link = table[[p]]$link,
        where = paste0("equation of `", prefix, p, "`"),
        main = main
      )
    }
  )
  stats::setNames(equations, estimated)
}

check_term_labels <- function(equations, table, prefix) {
  for (p in names(equations)) {
    for (tm in equations[[p]]@terms) {
      if (tm@label %in% parameter_candidates(table)) {
        stop_laplace(
          code = "conflict",
          sentence = paste0("`", tm@label, "` is a parameter of the distrib."),
          remedy = "Give the term a different `label`.",
          where = paste0("equation of `", prefix, p, "`")
        )
      }
    }
  }
}

# The left sides that say something else than a wrong name: `log(mu)`, the reference, a parameter of the copula.
check_left_side <- function(lhs, distrib, table, where) {
  key <- parameter_key(lhs)
  if (length(match_parameters(key, table)) > 0L) {
    return(invisible(NULL))
  }
  refuse <- function(code, sentence, remedy = NULL) {
    stop_laplace(code, sentence, remedy, where = where, argument = "formula")
  }
  bases <- vapply(table, function(e) e$base, character(1))
  if (is.call(lhs) && length(lhs) == 2L && is.symbol(lhs[[2L]]) && as.character(lhs[[2L]]) %in% bases) {
    refuse(
      "unknown_name",
      paste0("`", expr_text(lhs), "`: a link cannot be written on the left of a formula."),
      paste0("The link is given in the distrib, e.g. `link_", as.character(lhs[[2L]]), " = ", expr_text(lhs[[1L]]), "_link()`.")
    )
  }
  if (distrib@name %in% c("multinomial", "dirichlet") && key$base == "mu") {
    refuse("invalid_value", paste0("`", key_text(key), "` is not the ratio of a category to the reference."),
           paste0("The names are ", quoted(names(table)), "; the reference has no equation."))
  }
  if (S7::S7_inherits(distrib, copula_class) && key$base %in% c("cor", "nu")) {
    refuse(
      "unknown_name",
      paste0("`", key_text(key), "` is a parameter of the copula."),
      paste0("Write its equation in `subformulas` of `", distrib@name, "()`.")
    )
  }
}

parameter_name <- function(lhs) {
  gsub(" ", "", paste(deparse(lhs, width.cutoff = 500L), collapse = ""), fixed = TRUE)
}
