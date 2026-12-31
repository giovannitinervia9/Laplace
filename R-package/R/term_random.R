read_random <- function(call, env, eq_where) {
  where <- paste0(eq_where, ", term `", expr_text(call), "`")
  sig <- c("effects", "distrib", "correlated", "block", "hyper", "subformulas", "label")
  m <- match_term(call, sig, where)
  has_unnamed <- length(m$variables) > 0L
  has_named <- "effects" %in% names(m$named)
  if (!has_unnamed && !has_named) {
    stop_laplace("missing_argument", "`random()` needs an effect such as `1 | plate`.", where = where)
  }
  if (length(m$variables) > 1L || (has_unnamed && has_named)) {
    stop_laplace("invalid_value", "`random()` takes one effects expression.", where = where)
  }
  eff_expr <- if (has_unnamed) m$variables[[1L]] else m$named$effects
  eff_text <- expr_text(eff_expr)
  default_label <- paste0("random(", eff_text, ")")
  where <- paste0(eq_where, ", term `", default_label, "`")

  parsed <- parse_random_effects(eff_expr, env, where)
  cols <- parsed$columns
  only_intercept <- identical(cols, "(Intercept)")
  has_non_intercept <- !only_intercept

  block <- optional(m, "block", env, NULL)
  if (!is.null(block)) {
    block <- check_block_label(block, where)
  }

  label <- check_label(optional(m, "label", env, NULL), where)

  correlated <- optional(m, "correlated", env, NULL)
  if (!is.null(correlated)) {
    correlated <- check_flag(correlated, "correlated", where)
  }
  dval <- optional(m, "distrib", env, NULL)

  if (!is.null(block) && !is.null(correlated)) {
    stop_laplace(
      code = "invalid_value",
      sentence = "`correlated` cannot be given together with `block`.",
      where = where,
      argument = "correlated"
    )
  }

  if (!is.null(correlated)) {
    if (!is.null(dval)) {
      stop_laplace(
        code = "invalid_value",
        sentence = "`correlated` cannot be given together with `distrib`.",
        where = where,
        argument = "correlated"
      )
    }
    if (only_intercept) {
      stop_laplace(
        code = "invalid_value",
        sentence = "`correlated` is allowed only when there is a column other than `(Intercept)`.",
        where = where,
        argument = "correlated"
      )
    }
  }

  hval <- optional(m, "hyper", env, NULL)
  sf_val <- optional(m, "subformulas", env, NULL)

  given <- c(
    if (!is.null(dval)) "distrib",
    if (!is.null(hval)) "hyper",
    if (!is.null(sf_val)) "subformulas"
  )

  # `0 + x` is one column for a number and several for a factor: without data, the names
  # that the user wrote say which of the two default laws is meant.
  one_column <- length(cols) == 1L
  if (one_column && !only_intercept && is.null(dval) && is.null(correlated)) {
    one_column <- !any(grepl("^(sd|scale|cor)(\\[|$)", c(names(hval), subformula_names(sf_val))))
  }
  if (isTRUE(correlated) && !only_intercept) {
    one_column <- FALSE
  }
  resolved <- resolve_random_distrib(dval, correlated, one_column, only_intercept, block, where)
  pinfo <- random_effect_parameters(resolved$mode, resolved$distrib, cols, has_non_intercept)

  hyper <- if (is.null(hval)) numeric(0) else check_random_hyper(hval, pinfo, where)
  read <- read_random_subformulas(sf_val, pinfo, hyper, resolved, where)

  term_class(
    kind = "random",
    label = if (is.null(label)) default_label else label,
    text = default_label,
    values = list(
      columns = cols,
      formula = parsed$formula,
      grouping = parsed$grouping,
      grouping_columns = parsed$grouping_columns,
      correlated = correlated,
      has_non_intercept = has_non_intercept,
      block = block,
      given = given,
      distrib_mode = resolved$mode,
      distrib = resolved$distrib,
      params = pinfo$links,
      domains = pinfo$domains,
      level_links = pinfo$level_links,
      level_domains = pinfo$level_domains,
      hyper = hyper,
      subformulas = read$equations,
      for_all = read$for_all
    )
  )
}

parse_random_effects <- function(eff_expr, env, where) {
  if (is.call(eff_expr) && identical(eff_expr[[1L]], quote(`||`))) {
    stop_laplace(
      code = "invalid_value",
      sentence = "`||` is not used in `random()`.",
      remedy = "Write `|` and `correlated = FALSE`.",
      where = where
    )
  }
  if (!is.call(eff_expr) || !identical(eff_expr[[1L]], quote(`|`)) || length(eff_expr) != 3L) {
    stop_laplace(
      code = "invalid_value",
      sentence = paste0("`random()` needs `columns | grouping`, not `", expr_text(eff_expr), "`."),
      remedy = "Write `random(1 | plate)`.",
      where = where
    )
  }
  lhs <- eff_expr[[2L]]
  rhs <- eff_expr[[3L]]
  if (is.symbol(rhs) && nzchar(as.character(rhs))) {
    grouping <- as.character(rhs)
  } else if (
    is.call(rhs) &&
      identical(rhs[[1L]], quote(`:`)) &&
      length(rhs) == 3L &&
      is.symbol(rhs[[2L]]) &&
      is.symbol(rhs[[3L]])
  ) {
    grouping <- c(as.character(rhs[[2L]]), as.character(rhs[[3L]]))
  } else if (is.call(rhs) && identical(rhs[[1L]], quote(`/`)) && length(rhs) == 3L) {
    a <- expr_text(rhs[[2L]])
    b <- expr_text(rhs[[3L]])
    stop_laplace(
      code = "invalid_value",
      sentence = paste0("`", expr_text(rhs), "` cannot be used as a grouping in `random()`."),
      remedy = paste0("Write `random(1 | ", a, ") + random(1 | ", a, ":", b, ")`."),
      where = where
    )
  } else {
    stop_laplace(
      code = "invalid_value",
      sentence = paste0("`", expr_text(rhs), "` is not a valid grouping in `random()`."),
      remedy = "Write a column name or `a:b`.",
      where = where
    )
  }

  col_form <- stats::as.formula(call("~", lhs), env = env)
  cols <- linear_columns(col_form, where)
  if (length(cols) == 0L) {
    stop_laplace("invalid_value", "`random()` needs at least one column before `|`.", where = where)
  }
  list(columns = cols, formula = col_form, grouping = paste(grouping, collapse = ":"), grouping_columns = grouping)
}

# The distrib is that of the effect itself, on the scale of the equation. A transformed distrib becomes the one inside it,
# with `transformer` among its values.
prepare_effect_univariate <- function(d, where, what = "an effect") {
  if (d@name == "transformed") d <- transformed_effect(d, what, where)
  info <- univariate_laws[[d@name]]
  if (is.null(info)) {
    not_for_effects(paste0("`", d@name, "`"), paste("distrib of", what), where)
  }
  if (!info$effects) {
    if (info$discrete) {
      stop_laplace(
        code = "invalid_value",
        sentence = paste0(
          "`", d@name, "` is discrete; the distrib of ", what, " must be continuous, on the real line or on the positive numbers."
        ),
        where = where,
        argument = "distrib"
      )
    }
    stop_laplace(
      code = "invalid_value",
      sentence = paste0(
        "`", d@name, "` cannot be the distrib of ", what, ", which must be continuous, on the real line or on the positive numbers."
      ),
      where = where,
      argument = "distrib"
    )
  }
  if (is_positive_effect(d)) {
    if (!(d@name %in% positive_effect_laws)) refuse_positive_effect(d, what, where)
  } else if (!(info$location %in% names(d@held))) {
    d@held <- c(stats::setNames(0, info$location), d@held)
  }
  d
}

# The distribs of an effect that is positive, or whose exponential has that distrib. Their mean is estimated as the others.
positive_effect_laws <- c("gamma1", "exponential", "lognormal1", "weibull")

is_positive_effect <- function(d) !is_vector_distrib(d) && univariate_laws[[d@name]]$support[1L] == 0

refuse_positive_effect <- function(d, what, where) {
  same <- c(gamma2 = "gamma1", lognormal2 = "lognormal1")[d@name]
  stop_laplace(
    code = "not_available",
    sentence = paste0("`", d@name, "_distrib()` cannot be the distrib of ", what, " in this version."),
    remedy = if (is.na(same)) {
      "Give `gamma1_distrib()`, `lognormal1_distrib()` or `weibull_distrib()`."
    } else {
      paste0("Give `", same, "_distrib()`, which is the same distrib with other parameters.")
    },
    where = where,
    argument = "distrib"
  )
}

transformed_effect <- function(d, what, where) {
  inner <- d@values$distrib
  if (!(inner@name %in% names(univariate_laws)) || !is_positive_effect(inner) || d@values$transformer@name != "log_transform") {
    stop_laplace(
      code = "not_available",
      sentence = paste0(
        "in this version `transformed_distrib()` can be the distrib of ", what, " only with `log_transform()` and `gamma1_distrib()`, ",
        "`exponential_distrib()`, `lognormal1_distrib()` or `weibull_distrib()`."
      ),
      where = where,
      argument = "distrib"
    )
  }
  inner@held <- c(inner@held, d@held)
  inner@values$transformer <- d@values$transformer
  inner
}

not_for_effects <- function(name, role, where) {
  stop_laplace(
    code = "not_available",
    sentence = paste0(name, " cannot be the ", role, " in this version of the package."),
    where = where,
    argument = "distrib"
  )
}

prepare_effect_vector <- function(d, where, what = "an effect") {
  if (!(d@name %in% c("mvgaussian1", "mvgaussian2", "mvstudent_t1"))) {
    not_for_effects(paste0("`", d@name, "`"), paste("distrib of", what), where)
  }
  check_effect_matrix(d@matrix, what, where)
  for (nm in c("mu", "sd", "scale")) {
    if (is.list(d@links[[nm]])) {
      stop_laplace(
        code = "invalid_value",
        sentence = paste0("`link_", nm, "` must be one link here."),
        where = where,
        argument = "distrib"
      )
    }
  }
  d@held <- c(c(mu = 0), d@held)
  d
}

check_effect_matrix <- function(matrix, what, where) {
  struct <- matrix[[1L]]
  if (struct@name == "common_scale_matrix") {
    struct <- struct@values$correlation
  }
  of_responses <- struct@name == "factor_matrix" || (struct@name == "graph_matrix" && what != "an effect") ||
    (names(matrix) == "precision" && struct@name %in% c("unstructured_matrix", "diagonal_matrix"))
  if (of_responses) {
    not_for_effects(paste0("`", struct@name, "()`"), paste("matrix of the distrib of", what), where)
  }
}

subformula_names <- function(subformulas) {
  two_sided <- Filter(function(f) inherits(f, "formula") && length(f) == 3L, as.list(subformulas))
  vapply(two_sided, function(f) parameter_name(f[[2L]]), character(1))
}

resolve_random_distrib <- function(dval, correlated, one_column, only_intercept, block, where) {
  if (is.null(dval)) {
    if (!is.null(block) || one_column || isFALSE(correlated)) {
      return(list(mode = "univariate", distrib = prepare_effect_univariate(gaussian1_distrib(), where)))
    }
    return(list(mode = "vector", distrib = prepare_effect_vector(mvgaussian1_distrib(), where)))
  }
  if (S7::S7_inherits(dval, copula_class)) {
    stop_laplace(
      code = "invalid_value",
      sentence = paste0("`", dval@name, "()` cannot be given to `distrib` in `random()`."),
      remedy = "Write it in `joint_random()`, in `blocks`.",
      where = where,
      argument = "distrib"
    )
  }
  if (S7::S7_inherits(dval, distrib_class)) {
    if (is_precision_distrib(dval)) {
      stop_laplace(
        code = "invalid_value",
        sentence = paste0("`", dval@matrix[[1L]]@name, "()` is a matrix for the coefficients of a penalized term, not for random effects."),
        remedy = "Write `penalized(...)`.",
        where = where,
        argument = "distrib"
      )
    }
    if (is_vector_distrib(dval)) {
      if (!is.null(block)) {
        stop_laplace(
          code = "invalid_value",
          sentence = "with `block`, `distrib` must be for one column.",
          remedy = paste0("Write `joint_random(block = \"", block, "\", distrib = ...)` in `blocks`."),
          where = where,
          argument = "distrib"
        )
      }
      if (only_intercept) {
        stop_laplace(
          code = "invalid_value",
          sentence = "`distrib` cannot be a vector distrib when there is one column only.",
          where = where,
          argument = "distrib"
        )
      }
      return(list(mode = "vector", distrib = prepare_effect_vector(dval, where)))
    }
    return(list(mode = "univariate", distrib = prepare_effect_univariate(dval, where)))
  }
  if (is.list(dval)) {
    if (length(dval) == 0L) {
      stop_laplace("invalid_value", "`distrib` cannot be an empty list.", where = where, argument = "distrib")
    }
    if (only_intercept && length(dval) != 1L) {
      stop_laplace(
        code = "invalid_value",
        sentence = paste0("`distrib` has ", length(dval), " distribs for one column."),
        where = where,
        argument = "distrib"
      )
    }
    out <- vector("list", length(dval))
    for (i in seq_along(dval)) {
      el <- dval[[i]]
      check_object(el, distrib_class, "distrib", where, "gaussian1_distrib()")
      if (is_vector_distrib(el)) {
        stop_laplace(
          code = "invalid_value",
          sentence = "a list in `distrib` must contain univariate distribs only.",
          where = where,
          argument = "distrib"
        )
      }
      out[[i]] <- prepare_effect_univariate(el, where)
    }
    return(list(mode = "list", distrib = out))
  }
  check_object(dval, distrib_class, "distrib", where, "gaussian1_distrib()")
}

# `links` and `domains` are of the parameters whose names are known without data. `level_links` and
# `level_domains` are those of `name[...]` when the brackets may hold a level of a factor.
random_effect_parameters <- function(mode, distrib, cols, has_non_intercept) {
  links <- character(0)
  domains <- list()
  base_domains <- list()
  base_links <- list()
  if (mode == "univariate") {
    info <- univariate_laws[[distrib@name]]
    loc <- if (!is_positive_effect(distrib)) info$location
    free_p <- setdiff(names(info$parameters), c(loc, names(distrib@held)))
    for (p in free_p) {
      dom <- list(lower = info$parameters[[p]]$lower, upper = info$parameters[[p]]$upper)
      ltxt <- link_text(distrib@links[[p]])
      base_domains[[p]] <- dom
      base_links[[p]] <- ltxt
      if (length(cols) == 1L) {
        links[[p]] <- ltxt
        domains[[p]] <- dom
      } else {
        for (col in cols) {
          nm <- paste0(p, "[", col, "]")
          links[[nm]] <- ltxt
          domains[[nm]] <- dom
        }
      }
    }
  } else if (mode == "list") {
    loc <- unique(unlist(lapply(distrib, function(d) if (!is_positive_effect(d)) univariate_laws[[d@name]]$location)))
    use_cols <- length(distrib) == length(cols)
    for (j in seq_along(distrib)) {
      dj <- distrib[[j]]
      infoj <- univariate_laws[[dj@name]]
      free_p <- setdiff(names(infoj$parameters), c(if (!is_positive_effect(dj)) infoj$location, names(dj@held)))
      tag <- if (use_cols) cols[j] else as.character(j)
      for (p in free_p) {
        dom <- list(lower = infoj$parameters[[p]]$lower, upper = infoj$parameters[[p]]$upper)
        ltxt <- link_text(dj@links[[p]])
        base_domains[[p]] <- dom
        base_links[[p]] <- ltxt
        nm <- if (length(distrib) == 1L && length(cols) == 1L) p else paste0(p, "[", tag, "]")
        links[[nm]] <- ltxt
        domains[[nm]] <- dom
      }
    }
  } else {
    loc <- "mu"
    mp <- matrix_parameters(distrib, cols)
    links <- mp
    for (nm in names(mp)) {
      if (without_index(nm) %in% c("sd", "scale", "precision")) {
        domains[[nm]] <- list(lower = 0, upper = Inf)
      } else if (without_index(nm) == "cor") {
        # with three columns or more the correlations are estimated together
        # so are those of a graph, also when it is one
        domains[[nm]] <- list(
          lower = -1, upper = 1, together = sum(without_index(names(mp)) == "cor") > 1L || startsWith(mp[[nm]], "Cholesky scale")
        )
      } else if (without_index(nm) == "precision_correlation") {
        domains[[nm]] <- list(lower = -Inf, upper = Inf, together = TRUE)
      } else {
        domains[[nm]] <- list(lower = -Inf, upper = Inf)
      }
      base <- sub("\\[.*$", "", nm)
      numbered <- base %in% c("cor", "covariance") && has_numbered_coordinates(distrib, base)
      if ((nm != base && base %in% c("sd", "scale")) || numbered) {
        base_domains[[base]] <- domains[[nm]]
        base_links[[base]] <- if (numbered) sub(" given .*", "", mp[[nm]]) else mp[[nm]]
      }
    }
    if (distrib@name == "mvstudent_t1" && !("nu" %in% names(distrib@held))) {
      links[["nu"]] <- link_text(distrib@links$nu)
      domains[["nu"]] <- list(lower = 0, upper = Inf)
    }
  }
  list(
    links = links,
    domains = domains,
    locations = loc,
    level_links = if (has_non_intercept) base_links else list(),
    level_domains = if (has_non_intercept) base_domains else list()
  )
}

# The base of `name[...]` when its brackets may hold something that only the data tell, else NULL
name_known_with_data <- function(name, pinfo) {
  base <- sub("\\[.*$", "", name)
  if (grepl("^[^[]+\\[.+\\]$", name) && base %in% names(pinfo$level_links)) base else NULL
}

check_random_hyper <- function(hval, pinfo, where) {
  vals <- check_values(hval, "hyper", where)
  # `cor` alone is that of the only pair, and spaces do not count
  known <- names(pinfo$links)
  names(vals) <- vapply(names(vals), function(nm) {
    own <- known[without_spaces(known) == without_spaces(nm)]
    if (length(own) == 0L && nm == "cor") own <- known[without_index(known) == "cor"]
    if (length(own) == 1L) own else nm
  }, "")
  for (nm in names(vals)) {
    if (nm %in% pinfo$locations) {
      stop_laplace(
        code = "invalid_value",
        sentence = paste0("`", nm, "` is the location and cannot be held in `hyper`."),
        remedy = "Hold it in the distrib with `fixed_distrib(...)`.",
        where = where,
        argument = "hyper"
      )
    }
    if (is_covariance_entry(nm) || isTRUE(pinfo$domains[[nm]]$together)) {
      stop_laplace(
        code = "invalid_value",
        sentence = paste0("`", nm, "` ", not_alone(nm, "held")),
        where = where,
        argument = "hyper"
      )
    }
    base <- name_known_with_data(nm, pinfo)
    if (!(nm %in% names(pinfo$links)) && is.null(base)) {
      unknown_name(nm, names(pinfo$links), where, argument = "hyper")
    }
    dom <- if (nm %in% names(pinfo$links)) pinfo$domains[[nm]] else pinfo$level_domains[[base]]
    check_domain(nm, vals[[nm]], dom$lower, dom$upper, where)
  }
  vals
}

# The equations of the parameters of a law, by name. `for_all` has, for each name written without brackets, the parameters
# that it stands for: with the data there can be more.
read_random_subformulas <- function(sf_val, pinfo, hyper, resolved, where) {
  sf_val <- check_subformula_list(sf_val, "subformulas = list(sigma ~ 1 + x)", where)
  if (length(sf_val) == 0L) {
    return(list(equations = list(), for_all = list()))
  }
  held_in_distrib <- if (resolved$mode == "list") {
    unique(unlist(lapply(resolved$distrib, function(d) names(d@held))))
  } else {
    names(resolved$distrib@held)
  }
  equations <- list()
  for_all <- list()
  for (f in sf_val) {
    pname <- parameter_name(f[[2L]])
    own <- names(pinfo$links)[without_spaces(names(pinfo$links)) == pname]
    if (length(own) == 1L) pname <- own else if (startsWith(pname, "cor[")) pname <- key_text(parameter_key(f[[2L]]))
    if (pname %in% pinfo$locations) {
      stop_laplace(
        code = "invalid_value",
        sentence = paste0("`", pname, "` is the location and cannot have a subformula."),
        where = where,
        argument = "subformulas"
      )
    }
    all_names <- names(pinfo$links)
    if (pname %in% all_names) {
      targets <- pname
    } else {
      pref <- paste0(pname, "[")
      matches <- all_names[startsWith(all_names, pref)]
      if (length(matches) > 0L) {
        targets <- matches
      } else if (!is.null(name_known_with_data(pname, pinfo))) {
        targets <- pname
      } else if (pname %in% held_in_distrib) {
        stop_laplace(
          code = "conflict",
          sentence = paste0("`", pname, "` is already held."),
          where = where,
          argument = "subformulas"
        )
      } else {
        unknown_name(pname, all_names, where, argument = "subformulas")
      }
    }
    if (any(c(pname, targets) %in% names(hyper))) {
      stop_laplace(
        code = "conflict",
        sentence = paste0("`", pname, "` is already held in `hyper`."),
        where = where,
        argument = "subformulas"
      )
    }
    if (any(targets %in% names(equations))) {
      stop_laplace(
        code = "conflict",
        sentence = paste0("`", pname, "` has two subformulas."),
        where = where,
        argument = "subformulas"
      )
    }
    eq_where <- paste0(where, ", equation of `", pname, "`")
    # a name without brackets is that of every column, each with coefficients of its own
    if (!grepl("[", pname, fixed = TRUE)) {
      for_all[[pname]] <- targets
    }
    for (p in targets) {
      equations[[p]] <- read_equation(
        f,
        parameter = p,
        link = if (p %in% all_names) pinfo$links[[p]] else pinfo$level_links[[name_known_with_data(p, pinfo)]],
        where = eq_where,
        own_terms = FALSE
      )
    }
  }
  list(equations = equations, for_all = for_all)
}
