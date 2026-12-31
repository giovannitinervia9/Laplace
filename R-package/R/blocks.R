#' Joint law for a block of random effects
#'
#' Builds a block specification for a joint law on `random()` terms that share the same `block` name and the same
#' grouping variable.
#' It is passed to the `blocks` argument of \code{\link{laplace_model}}.
#'
#' For each level of the grouping variable, the vector of random effects across the terms in `block` follows the
#' specified joint law (Laird and Ware, 1982).
#' When `distrib` is \code{\link{gaussian_copula}}, the laws given in the individual `random()` terms are its margins
#' (Song, 2000).
#' When `distrib` is \code{\link{mvgaussian1_distrib}} or \code{\link{mvstudent_t1_distrib}} (Lange, Little and Taylor,
#' 1989), it replaces the laws of the individual `random()` terms, so those terms cannot set `distrib`, `hyper`, or
#' `subformulas`.
#' Its location `mu` is fixed at `0`.
#' In \code{\link{laplace_model}}, the terms of a block must span more than one column and share the same grouping.
#' A block of `random()` terms without an entry in `blocks` uses \code{\link{gaussian_copula}} by default.
#'
#' With `gaussian_copula()`, each effect keeps the distrib of its own `random()` term, and the distribs can differ.
#' Each can be \code{\link{gaussian1_distrib}}, \code{\link{gaussian2_distrib}}, \code{\link{gaussian3_distrib}},
#' \code{\link{student_t1_distrib}}, \code{\link{student_t2_distrib}}, \code{\link{logistic_distrib}},
#' \code{\link{cauchy_distrib}}, \code{\link{gumbel_distrib}}, \code{\link{skewnormal_distrib}},
#' \code{\link{pseudohuber_distrib}}, \code{\link{gamma1_distrib}}, \code{\link{lognormal1_distrib}}, or
#' \code{\link{weibull_distrib}}. The last three can also be inside \code{\link{transformed_distrib}} with
#' \code{\link{log_transform}}, as in \code{\link{random}}.
#' A block joins at most 16 effects of a level.
#' Let \eqn{u_{gk}} be effect \eqn{k} of level \eqn{g}, \eqn{F_k} the cumulative distribution function of its distrib, and
#' \eqn{\Phi} the standard normal cumulative distribution function.
#' The normal scores \eqn{z_{gk} = \Phi^{-1}\bigl(F_k(u_{gk})\bigr)} of level \eqn{g} are jointly normal, with the
#' correlation matrix of the copula.
#' The parameters `cor[a, b]` are the correlations of these scores.
#' They are the correlations of the effects only when both effects are normal.
#'
#' With \code{\link{student_t_copula}} the scores are \eqn{t_{gk} = T_\nu^{-1}\bigl(F_k(u_{gk})\bigr)}, where \eqn{T_\nu} is
#' the cumulative distribution function of the Student t distribution with `nu` degrees of freedom, and they follow a
#' multivariate Student t distribution with the correlation matrix `cor`.
#' Large effects of a level then occur together more often than with \code{\link{gaussian_copula}}, so the effects are not
#' independent when `cor` is 0.
#' With few rows for each level the estimate of `nu` can be much too large, and \code{\link{AIC.laplace_fit}} can choose
#' `gaussian_copula()` when the effects follow `student_t_copula()`.
#' In simulations with a Gaussian response, 400 levels and `nu = 4`, it did so in 82 per cent of the samples with 10 rows
#' for each level, in 44 per cent with 20 rows and in 8 per cent with 40 rows.
#' The estimated correlation was on average within 0.02 of the true one, a little low.
#' More levels do not change this, and more rows for each level do.
#' With 4 rows for each level the data themselves say little about `nu`, whatever the method.
#' With few rows and a small `nu` the fit can also take a minute and end without converging: hold `nu` at a larger value,
#' such as `hyper = c(nu = 8)`, or use `gaussian_copula()`.
#'
#' @param block Non-empty character string naming the block, matching the `block` argument of `random()` terms in the
#'   model. It has no default. The name `"copula"` is refused here, and the name of a parameter or the label of a term is
#'   refused by \code{\link{laplace_model}}.
#' @param distrib Joint law: \code{\link{gaussian_copula}}, \code{\link{student_t_copula}},
#'   \code{\link{mvgaussian1_distrib}}, or \code{\link{mvstudent_t1_distrib}}. Precision distribs are refused here,
#'   and \code{\link{mvpowerexp1_distrib}} is refused by \code{\link{laplace_model}}. A copula with `margins` or held parameters, a vector distrib with
#'   \code{\link{factor_matrix}}, and a named list passed to `link_mu`, `link_sd` or `link_scale` are also refused.
#' @param subformulas List of two-sided formulas for parameters of a vector `distrib`, or `NULL`. With `NULL`, each
#'   parameter has an intercept only. A formula outside a list is refused, and when `distrib` is a copula, `subformulas`
#'   must be passed to the copula instead.
#' @param hyper Named numeric vector (or named list of single finite numbers) of fixed values for parameters of the
#'   joint law, or `NULL`. With `NULL`, all parameters of the joint law are estimated. The location `mu`, a single
#'   number of a matrix whose numbers are estimated together, such as `cor[a, b]`, and values outside the domain are
#'   refused by \code{\link{laplace_model}}.
#'
#' @return A random-effect block specification for the `blocks` argument of \code{\link{laplace_model}}.
#' @references
#' Laird, N. M. and Ware, J. H. (1982). Random-effects models for longitudinal data. *Biometrics*, 38(4), 963--974.
#' \doi{10.2307/2529876}
#'
#' Song, P. X.-K. (2000). Multivariate dispersion models generated from Gaussian copula. *Scandinavian Journal of
#' Statistics*, 27(2), 305--320. \doi{10.1111/1467-9469.00191}
#'
#' Lange, K. L., Little, R. J. A. and Taylor, J. M. G. (1989). Robust statistical modeling using the t distribution.
#' *Journal of the American Statistical Association*, 84(408), 881--896. \doi{10.1080/01621459.1989.10478852}
#' @seealso \code{\link{joint_penalized}}, \code{\link{gaussian_copula}}, \code{\link{student_t_copula}},
#'   \code{\link{mvgaussian1_distrib}}, \code{\link{laplace_model}}
#' @examples
#' joint_random(block = "u", distrib = gaussian_copula())
#' joint_random(block = "u", distrib = mvstudent_t1_distrib(), hyper = c(nu = 4))
#'
#' \dontrun{
#' # a normal intercept and a slope with a Student t distrib for each chick
#' m <- laplace_model(
#'   response = weight,
#'   distrib = gamma1_distrib(),
#'   formula = list(
#'     mu ~ 1 + Time +
#'       random(1 | Chick, block = "u", distrib = gaussian1_distrib()) +
#'       random(
#'         0 + Time | Chick,
#'         block = "u",
#'         distrib = fixed_distrib(distrib = student_t1_distrib(), values = c(nu = 4))
#'       )
#'   ),
#'   blocks = list(
#'     joint_random(block = "u", distrib = gaussian_copula())
#'   )
#' )
#' f <- laplace(model = m, data = ChickWeight)
#' summary(object = f)
#' }
#' @export
joint_random <- function(block, distrib = gaussian_copula(), subformulas = NULL, hyper = NULL) {
  exact_arguments("joint_random")
  where <- "`joint_random()`"
  if (missing(block)) {
    stop_laplace("missing_argument", "`block` is required.", where = where, argument = "block")
  }
  block <- check_block_label(block, where)
  if (S7::S7_inherits(distrib, copula_class)) {
    if (!is.null(subformulas)) {
      stop_laplace(
        code = "invalid_value",
        sentence = "`subformulas` cannot be given in `joint_random()` with a copula.",
        remedy = paste0("Write them in `", distrib@name, "(subformulas = ...)`."),
        where = where,
        argument = "subformulas"
      )
    }
    check_block_copula(distrib, where)
  } else if (S7::S7_inherits(distrib, distrib_class)) {
    if (is_precision_distrib(distrib)) {
      stop_laplace(
        code = "invalid_value",
        sentence = paste0("`", distrib@matrix[[1L]]@name, "()` is a matrix for the coefficients of a penalized term, not for random effects."),
        remedy = "Write `penalized(...)`.",
        where = where,
        argument = "distrib"
      )
    }
    if (!is_vector_distrib(distrib)) {
      stop_laplace(
        code = "invalid_value",
        sentence = paste0("`", distrib@name, "` cannot be the distrib of `joint_random()`."),
        remedy = "Use `gaussian_copula()`, `mvgaussian1_distrib()` or `mvstudent_t1_distrib()`.",
        where = where,
        argument = "distrib"
      )
    }
  } else {
    stop_laplace(
      code = "invalid_value",
      sentence = "`distrib` must be a copula or a vector distrib.",
      remedy = "Use `gaussian_copula()`, `mvgaussian1_distrib()` or `mvstudent_t1_distrib()`.",
      where = where,
      argument = "distrib"
    )
  }
  if (!is.null(hyper)) {
    hyper <- check_values(hyper, "hyper", where)
  }
  sf <- check_subformula_list(subformulas, "subformulas = list(cor ~ 1 + x)", where)
  block_class(kind = "joint_random", block = block, distrib = distrib, subformulas = sf, hyper = hyper)
}

#' Joint law for a block of penalized terms
#'
#' Builds a block specification for a joint vector law on `penalized()` terms across different equations.
#' It is passed to the `blocks` argument of \code{\link{laplace_model}}.
#'
#' In \code{\link{laplace_model}}, the `penalized()` terms that belong to `block` must appear in at least two different
#' equations, must have the same columns, and cannot set `distrib`, `groups`, `penalty_weights`, `diff`, or `hyper` on
#' the terms themselves.
#' For each column, its coefficients across those equations form one vector \eqn{b}, and the penalty added to the
#' negative log-likelihood is minus the log-density of `distrib` evaluated at \eqn{b} with \eqn{\mu = 0}.
#' With \code{\link{mvgaussian2_distrib}} and \code{\link{random_walk_matrix}}, the block therefore penalizes
#' differences across the equations in the order in which they appear (Besag and Kooperberg, 1995; Fahrmeir and Lang,
#' 2001); \code{\link{mvstudent_t1_distrib}} gives a heavy-tailed joint penalty (Lange, Little and Taylor, 1989).
#'
#' @param block Non-empty character string naming the block, matching the `block` argument of `penalized()` terms in the
#'   model. It has no default. The name `"copula"` is refused here, and the name of a parameter or the label of a term is
#'   refused by \code{\link{laplace_model}}.
#' @param distrib Vector distrib: \code{\link{mvgaussian1_distrib}}, \code{\link{mvgaussian2_distrib}} (with
#'   \code{\link{random_walk_matrix}} or \code{\link{known_matrix}}), or \code{\link{mvstudent_t1_distrib}}. It has no
#'   default. Every other distrib is refused by \code{\link{laplace_model}}, and so are the structures
#'   \code{\link{graph_matrix}} and \code{\link{factor_matrix}}, a precision that is an \code{\link{unstructured_matrix}}
#'   or a \code{\link{diagonal_matrix}}, and a named list passed to `link_mu`, `link_sd` or `link_scale`.
#' @param hyper Named numeric vector (or named list of single finite numbers) of fixed values for parameters of
#'   `distrib`, or `NULL`. With `NULL`, all parameters of `distrib` are estimated. The location `mu`, a single numbered
#'   number of a matrix whose numbers are estimated together, such as `cor[a, b]`, and values outside the domain are refused by \code{\link{laplace_model}}.
#'
#' @return A penalized-term block specification for the `blocks` argument of \code{\link{laplace_model}}.
#' @references
#' Besag, J. and Kooperberg, C. (1995). On conditional and intrinsic autoregressions. *Biometrika*, 82(4), 733--746.
#' \doi{10.1093/biomet/82.4.733}
#'
#' Fahrmeir, L. and Lang, S. (2001). Bayesian inference for generalized additive mixed models based on Markov random
#' field priors. *Journal of the Royal Statistical Society Series C: Applied Statistics*, 50(2), 201--220.
#' \doi{10.1111/1467-9876.00229}
#'
#' Lange, K. L., Little, R. J. A. and Taylor, J. M. G. (1989). Robust statistical modeling using the t distribution.
#' *Journal of the American Statistical Association*, 84(408), 881--896. \doi{10.1080/01621459.1989.10478852}
#' @seealso \code{\link{joint_random}}, \code{\link{mvgaussian1_distrib}}, \code{\link{mvgaussian2_distrib}},
#'   \code{\link{mvstudent_t1_distrib}}, \code{\link{laplace_model}}
#' @examples
#' joint_penalized(block = "b", distrib = mvgaussian1_distrib())
#' joint_penalized(block = "b", distrib = mvstudent_t1_distrib(), hyper = c(nu = 4))
#' @export
joint_penalized <- function(block, distrib, hyper = NULL) {
  exact_arguments("joint_penalized")
  where <- "`joint_penalized()`"
  if (missing(block)) {
    stop_laplace("missing_argument", "`block` is required.", where = where, argument = "block")
  }
  block <- check_block_label(block, where)
  if (missing(distrib)) {
    stop_laplace("missing_argument", "`distrib` is required.", where = where, argument = "distrib")
  }
  if (!S7::S7_inherits(distrib, distrib_class) || !is_vector_distrib(distrib)) {
    stop_laplace(
      code = "invalid_value",
      sentence = "`distrib` must be a vector distrib such as `mvgaussian1_distrib()`.",
      where = where,
      argument = "distrib"
    )
  }
  if (!is.null(hyper)) {
    hyper <- check_values(hyper, "hyper", where)
  }
  block_class(kind = "joint_penalized", block = block, distrib = distrib, subformulas = list(), hyper = hyper)
}

check_block_copula <- function(copula, where) {
  refuse <- function(sentence, remedy = NULL) {
    stop_laplace("invalid_value", sentence, remedy, where = where, argument = "distrib")
  }
  if (!is.null(copula@values$margins)) {
    refuse("`margins` cannot be given in a block: the distribs of the terms are the margins.")
  }
  if (length(copula@held) > 0L) {
    refuse(
      "a parameter of the copula of a block is held in `hyper`, not with `fixed_distrib()`.",
      paste0("Write `hyper = c(", named_numbers(copula@held), ")`.")
    )
  }
}

check_block_label <- function(x, where) {
  if (!is.character(x) || length(x) != 1L || is.na(x) || !nzchar(x)) {
    stop_laplace(
      code = "invalid_value",
      sentence = "`block` must be a non-empty string.",
      where = where,
      argument = "block"
    )
  }
  if (identical(x, "copula")) {
    stop_laplace(
      code = "invalid_value",
      sentence = "`block` cannot be \"copula\".",
      where = where,
      argument = "block"
    )
  }
  x
}

block_text <- function(x) {
  d <- x@distrib
  dtxt <- if (S7::S7_inherits(d, copula_class)) {
    copula_text(d)
  } else {
    paste0(d@name, "_distrib(", names(d@matrix)[1L], " = ", call_text(d@matrix[[1L]]), ")")
  }
  htxt <- if (length(x@hyper) > 0L) paste0(", hyper = c(", named_numbers(x@hyper), ")") else ""
  paste0(x@kind, "(block = \"", x@block, "\", distrib = ", dtxt, htxt, ")")
}

resolve_blocks <- function(equations, blocks, all_params) {
  if (is.null(blocks)) {
    block_objs <- list()
  } else if (S7::S7_inherits(blocks, block_class)) {
    block_objs <- list(blocks)
  } else if (is.list(blocks) && all(vapply(blocks, function(b) S7::S7_inherits(b, block_class), logical(1)))) {
    block_objs <- blocks
  } else {
    stop_laplace(
      code = "invalid_value",
      sentence = "`blocks` must be a `joint_random()` or `joint_penalized()` object, or a list of them.",
      remedy = "Write `joint_random(block = \"u\")`.",
      where = "`laplace_model()`",
      argument = "blocks"
    )
  }

  obj_map <- list()
  for (b in block_objs) {
    if (b@block %in% names(obj_map)) {
      stop_laplace(
        code = "conflict",
        sentence = paste0("block `", b@block, "` has two specifications."),
        where = paste0("block `", b@block, "`")
      )
    }
    obj_map[[b@block]] <- b
  }

  all_term_labels <- character(0)
  block_terms <- list()
  for (path in names(equations)) {
    for (it in all_terms(equations[[path]], path)) {
      tm <- it$term
      all_term_labels <- c(all_term_labels, tm@label)
      lbl <- tm@values$block
      if (!is.null(lbl)) {
        block_terms[[lbl]][[length(block_terms[[lbl]]) + 1L]] <- it
      }
    }
  }

  for (lbl in names(obj_map)) {
    if (!(lbl %in% names(block_terms))) {
      remedy <- if (length(block_terms) > 0L) {
        paste0("The blocks of the terms are ", quoted(names(block_terms)), ".")
      } else {
        NULL
      }
      stop_laplace(
        code = "unknown_name",
        sentence = paste0("no term has `block = \"", lbl, "\"`."),
        remedy = remedy,
        where = paste0("block `", lbl, "`"),
        argument = "blocks"
      )
    }
  }

  out <- list()
  for (lbl in names(block_terms)) {
    where <- paste0("block `", lbl, "`")
    if (lbl %in% all_params) {
      stop_laplace(
        code = "conflict",
        sentence = paste0("`", lbl, "` is the name of a parameter, not of a block."),
        where = where
      )
    }
    if (lbl %in% all_term_labels) {
      stop_laplace(
        code = "conflict",
        sentence = paste0("`", lbl, "` is the label of a term, not of a block."),
        where = where
      )
    }
    items <- block_terms[[lbl]]
    fns <- unique(vapply(
      items,
      function(it) if (it$term@kind == "random") "random" else it$term@values$fn,
      character(1)
    ))
    if (length(fns) > 1L) {
      stop_laplace(
        code = "conflict",
        sentence = paste0("block `", lbl, "` mixes `", fns[1L], "()` and `", fns[2L], "()`."),
        where = where
      )
    }
    bkind <- fns[1L]
    obj <- obj_map[[lbl]]
    if (!is.null(obj)) {
      if (bkind == "random" && obj@kind != "joint_random") {
        stop_laplace(
          code = "invalid_value",
          sentence = paste0("block `", lbl, "` has `random()` terms: use `joint_random()`."),
          where = where
        )
      }
      if (bkind == "penalized" && obj@kind != "joint_penalized") {
        stop_laplace(
          code = "invalid_value",
          sentence = paste0("block `", lbl, "` has `penalized()` terms: use `joint_penalized()`."),
          where = where
        )
      }
      if (bkind == "group_lasso") {
        stop_laplace(
          code = "invalid_value",
          sentence = paste0("block `", lbl, "` has `group_lasso()` terms and does not take `", obj@kind, "()`."),
          where = where
        )
      }
    }
    out[[lbl]] <- if (bkind == "random") {
      resolve_random_block(lbl, items, obj, where)
    } else {
      resolve_penalized_block(lbl, bkind, items, obj, where)
    }
  }
  out
}

resolve_random_block <- function(lbl, items, obj, where) {
  groupings <- unique(vapply(items, function(it) it$term@values$grouping, character(1)))
  if (length(groupings) > 1L) {
    stop_laplace(
      code = "invalid_value",
      sentence = paste0("block `", lbl, "` has different groupings: `", groupings[1L], "` and `", groupings[2L], "`."),
      where = where
    )
  }
  cols <- unlist(lapply(items, function(it) paste0(it$path, ":", it$term@values$columns)), use.names = FALSE)
  any_non_int <- any(vapply(items, function(it) isTRUE(it$term@values$has_non_intercept), logical(1)))
  if (length(cols) <= 1L && !any_non_int) {
    stop_laplace(
      code = "invalid_value",
      sentence = paste0("the block `", lbl, "` has one column only."),
      where = where
    )
  }
  distrib <- if (is.null(obj)) gaussian_copula() else obj@distrib
  hval <- if (is.null(obj)) NULL else obj@hyper

  if (S7::S7_inherits(distrib, copula_class)) {
    vd <- vector_law_of_copula(distrib)
    sf_val <- distrib@subformulas
    whole <- FALSE
    out_distrib <- distrib
  } else {
    for (it in items) {
      if (length(it$term@values$given) > 0L) {
        stop_laplace(
          code = "conflict",
          sentence = paste0(
            "the block `", lbl, "` has its own distrib for all its terms: `", it$term@values$given[1L],
            "` cannot be given in `", it$term@text, "`."
          ),
          where = where
        )
      }
    }
    vd <- prepare_effect_vector(distrib, where)
    sf_val <- obj@subformulas
    whole <- TRUE
    out_distrib <- vd
  }
  # the columns of a factor are known only with the data
  if (!whole && !any_non_int) check_matrix_columns(distrib@values$correlation, cols)
  pinfo <- random_block_parameters(out_distrib, whole, cols, any_non_int)
  resolved <- list(mode = "vector", distrib = vd)
  hyper <- if (is.null(hval)) numeric(0) else check_random_hyper(hval, pinfo, where)
  read <- read_random_subformulas(sf_val, pinfo, hyper, resolved, where)
  list(
    kind = "random",
    block = lbl,
    grouping = groupings[1L],
    whole = whole,
    roots = unique(vapply(items, function(it) it$path, "")),
    distrib = out_distrib,
    columns = cols,
    params = pinfo$links,
    domains = pinfo$domains,
    level_links = pinfo$level_links,
    level_domains = pinfo$level_domains,
    hyper = hyper,
    subformulas = read$equations,
    for_all = read$for_all
  )
}

vector_law_of_copula <- function(copula) {
  if (copula@name == "gaussian_copula") {
    mvgaussian1_distrib(correlation = copula@values$correlation)
  } else {
    mvstudent_t1_distrib(correlation = copula@values$correlation, link_nu = copula@values$link_nu)
  }
}

# The parameters of the law of a block: without the standard deviations when it is a copula, since they are in the terms.
random_block_parameters <- function(distrib, whole, columns, has_non_intercept) {
  if (whole) {
    return(random_effect_parameters("vector", distrib, columns, has_non_intercept))
  }
  pinfo <- random_effect_parameters("vector", vector_law_of_copula(distrib), columns, has_non_intercept)
  fields <- c("links", "domains", "level_links", "level_domains")
  pinfo[fields] <- lapply(pinfo[fields], function(x) x[!(without_index(as.character(names(x))) %in% c("sd", "scale"))])
  pinfo
}

resolve_penalized_block <- function(lbl, bkind, items, obj, where) {
  if (length(items) < 2L) {
    stop_laplace(
      code = "invalid_value",
      sentence = paste0("the block `", lbl, "` has one term only."),
      where = where
    )
  }
  paths <- vapply(items, function(it) it$path, character(1))
  if (anyDuplicated(paths)) {
    stop_laplace(
      code = "invalid_value",
      sentence = paste0("the terms of block `", lbl, "` must be in different equations."),
      where = where
    )
  }
  cols1 <- items[[1L]]$term@values$columns
  for (it in items[-1L]) {
    if (!identical(it$term@values$columns, cols1)) {
      stop_laplace(
        code = "invalid_value",
        sentence = paste0("the terms of block `", lbl, "` must have the same columns."),
        where = where
      )
    }
  }
  expr_txt <- items[[1L]]$term@values$expr
  if (bkind == "penalized") {
    if (is.null(obj)) {
      stop_laplace(
        code = "missing_argument",
        sentence = paste0("block `", lbl, "` needs a `joint_penalized()` in `blocks`."),
        remedy = paste0("Write `joint_penalized(block = \"", lbl, "\", distrib = mvgaussian1_distrib())`."),
        where = where
      )
    }
    vd <- prepare_effect_vector(obj@distrib, where, what = "a coefficient")
    pinfo <- random_effect_parameters("vector", vd, paths, FALSE)
    hyper <- if (is.null(obj@hyper)) numeric(0) else check_random_hyper(obj@hyper, pinfo, where)
    list(
      kind = "penalized",
      block = lbl,
      expr = expr_txt,
      distrib = vd,
      equations = paths,
      params = pinfo$links,
      domains = pinfo$domains,
      hyper = hyper
    )
  } else {
    t1 <- items[[1L]]$term@values
    checks <- list(
      list(field = "groups", arg = "groups"),
      list(field = "hyper", arg = "sigma"),
      list(field = "candidates", arg = "sigma"),
      list(field = "path", arg = "n_sigma"),
      list(field = "min_ratio", arg = "min_ratio")
    )
    for (it in items[-1L]) {
      ti <- it$term@values
      for (ch in checks) {
        if (!identical(ti[[ch$field]], t1[[ch$field]])) {
          stop_laplace(
            code = "conflict",
            sentence = paste0("the terms of block `", lbl, "` have a different `", ch$arg, "`."),
            where = where
          )
        }
      }
    }
    list(
      kind = "group_lasso",
      block = lbl,
      expr = expr_txt,
      equations = paths,
      groups = t1$groups,
      hyper = t1$hyper,
      params = t1$params,
      domains = t1$domains,
      path = t1$path,
      candidates = t1$candidates,
      min_ratio = t1$min_ratio
    )
  }
}
