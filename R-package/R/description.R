# The description of a model for the C++ library: the text that `laplace::model` reads (docs/manual/pages/model.dox).
# What needs the data is not here but in model_data(), whose `model` has the names of the columns of the table. Of a model
# without data the columns have the names of the formula.

# `weights` is the name of a column of the table. `on_criterion`: the coefficients without a law, and the part of a smooth
# without a penalty, have that role, by which
# the library maximizes over them instead of integrating them. `book` keeps how the library names what R names, for
# library_names.R.
description_text <- function(m, weights = NULL, on_criterion = FALSE, book = new.env(parent = emptyenv())) {
  json_text(describe_model(m, weights, on_criterion, book))
}

json_text <- function(x) {
  as.character(jsonlite::toJSON(x, auto_unbox = TRUE, digits = I(17), null = "null", pretty = 2))
}

no_description <- function(what, where) {
  stop_laplace(
    "not_available", paste0(what, " is not supported in this version of the package."),
    where = where
  )
}

# A list without its NULL and empty elements.
members <- function(...) Filter(function(x) length(x) > 0L, list(...))
# A vector that stays an array also with one element.
# The columns of a formula by their names in the table, when the data are known.
in_table <- function(columns, table) ifelse(columns %in% names(table), table[columns], columns)
array_of <- function(x) if (length(x) > 0L) I(unname(x))
column_text <- function(captured) if (!is.null(captured)) as.character(captured$expression)
constant_term <- function(book) members(kind = "intercept", role = book$role)
value_term <- function(name) list(kind = "value", value = name)
held_intercept <- function(value) list(kind = "intercept", hold = array_of(value))
is_only_intercept <- function(terms) {
  length(terms) == 1L && identical(terms[[1L]][names(terms[[1L]]) != "role"], list(kind = "intercept"))
}

describe_model <- function(m, weights = NULL, on_criterion = FALSE, book = new.env(parent = emptyenv())) {
  # what is said once and read in several places is collected in the book while the equations are described
  book$model <- m
  book$role <- if (on_criterion) "on_criterion"
  book$values <- list()
  book$blocks <- list()
  book$block_terms <- list()
  book$levels <- list()
  start_names(book)
  collect_references(book)

  equations <- describe_parameters(m, book)
  copula <- list()
  for (p in names(m@copula_equations)) {
    in_library <- correlation_in_library(p, names(m@copula_parameters), on_cholesky_scale(m@copula_parameters[[p]]))
    book$equations[[paste0("copula:", p)]] <- in_library
    terms <- describe_equation(m@copula_equations[[p]], paste0("copula:", p), NULL, book)
    link <- if (p == "nu") described_link(m@distrib@values$link_nu, log_link())
    if (!is.null(link) || !is_only_intercept(terms)) {
      copula[[in_library]] <- members(link = link, terms = terms)
    }
  }
  for (b in m@blocks) {
    if (b$kind == "random") {
      book$blocks[[b$block]] <- describe_block(b, book)
    }
  }
  c(
    list(format = 1, response = describe_response(m)),
    members(
      weights = weights,
      parameters = c(equations$parameters, copula),
      component_weight = equations$component_weight,
      transitions = equations$transitions,
      values = book$values,
      blocks = book$blocks,
      recursions = book$recursions
    )
  )
}

# ---------------------------------------------------------------- what other places read

# Finds which equations and terms are read by name, which numbers are the first of a shared group, and the recursions.
collect_references <- function(book) {
  m <- book$model
  book$read <- character(0)    # equations and terms that become a named value
  book$first <- character(0)   # coefficients and hyperparameters that others are equal to
  book$columns <- list()       # by the name of a coefficient in `first`, the columns that share it
  book$by_label <- character(0) # those of `first` that are one level of a factor, or are shared with one
  book$at_variables <- character(0) # curves read at more than one variable, by the name of their first place
  book$at_first <- list()      # and their description there
  whole <- of_equations <- character(0)
  gas <- same_terms <- list()
  root <- NULL
  walk_model(
    m,
    on_equation = function(eq, paths) {
      if (paths[1L] %in% names(m@equations)) root <<- paths[1L]
      book$read <- c(book$read, eq@same_as)
      whole <<- c(whole, paste0(paths[1L], ":", eq@columns))
      for (col in names(eq@equal)) {
        first <- eq@equal[[col]]
        of_equations <<- c(of_equations, first)
        if (!(col %in% eq@columns)) book$by_label <- c(book$by_label, first)
        book$first <- c(book$first, first)
        book$columns[[first]] <- c(book$columns[[first]], col)
      }
      eq
    },
    on_term = function(tm, paths) {
      first <- tm@values$same_as
      curve <- if (tm@kind %in% c("s", "te")) tm@values$variables
      if (!is.null(first)) {
        same_terms[[paths[1L]]] <<- first
        if (!identical(book$curves[[first]], curve)) {
          if (tm@kind == "te") no_description(paste0("one curve at two sets of variables, `", first, "` and `", paths[1L], "`,"), "`shared`")
          book$at_variables <- c(book$at_variables, first)
        }
      }
      book$curves[[paths[1L]]] <- curve
      book$first <- c(book$first, unlist(tm@values$equal))
      for (ref in tm@values$references) {
        if (startsWith(ref, "predictor_of(")) {
          book$read <- c(book$read, referred_parameter(ref, root, m))
        }
      }
      if (tm@kind == "gas") gas[[paths[1L]]] <<- tm
      tm
    },
    on_block = function(b, paths) {
      book$first <- c(book$first, unlist(b$equal))
      b
    }
  )
  # one curve read at several variables stays a term of each equation; one with the same variable everywhere is a value
  book$read <- c(book$read, setdiff(unlist(same_terms), book$at_variables))
  # the column of the first coefficient of each group
  walk_model(
    m,
    on_equation = function(eq, paths) {
      for (col in eq@columns) {
        nm <- paste0(paths[1L], ":", col)
        if (nm %in% names(book$columns)) book$columns[[nm]] <- c(col, book$columns[[nm]])
      }
      eq
    },
    on_term = function(tm, paths) tm,
    on_block = function(b, paths) b
  )
  book$by_label <- unique(c(book$by_label, setdiff(of_equations, whole)))
  if (length(gas) > 0L && !is.null(components_of(m@distrib))) {
    no_description("`gas()` with components or states", "`laplace_model()`")
  }
  alone <- length(gas) == 1L && all(vapply(
    gas,
    function(tm) length(tm@values$p_cross) + length(tm@values$q_cross) == 0L && is.null(tm@values$subformulas$omega),
    logical(1)
  ))
  book$joint_gas <- length(gas) > 0L && !alone
}

# The name of the parameter in `predictor_of(mu)`, read in the equation of `root`.
referred_parameter <- function(text, root, m) {
  written <- sub("^[a-z_]+\\((.*)\\)$", "\\1", text)
  found <- resolve_reference(key_of_name(written), root, m@parameters)
  if (is.null(found)) {
    no_description(paste0("`", text, "`"), "`laplace_model()`")
  }
  found
}

# ---------------------------------------------------------------- parameters

components_of <- function(distrib) {
  if (S7::S7_inherits(distrib, copula_class) || !(distrib@name %in% c("mixture", "hidden_markov"))) {
    return(NULL)
  }
  if (distrib@name == "mixture") distrib@values$components else distrib@values$states
}

has_estimated_init <- function(distrib) {
  !S7::S7_inherits(distrib, copula_class) && distrib@name == "hidden_markov" && distrib@values$init@name == "estimated_init"
}

# The name of a parameter in the library, and the number of its component.
parameter_place <- function(entry, m) {
  index <- vapply(entry$indices, function(i) i[1L], character(1))
  component <- NULL
  if (!is.null(components_of(m@distrib)) && !(entry$base %in% c("weight", "transition"))) {
    component <- index[length(index)]
    index <- index[-length(index)]
  }
  several <- !is.null(response_columns(m@response))
  copula <- S7::S7_inherits(m@distrib, copula_class)
  key <- if (entry$base %in% c("cor", "precision_correlation") || on_cholesky_scale(entry)) {
    same <- Filter(function(e) e$base == entry$base && (is.null(component) || identical(e$indices[[length(e$indices)]][1L], component)), m@parameters)
    alike <- vapply(same, function(e) indexed_name(e$base, vapply(e$indices, function(i) i[1L], "")[seq_along(index)]), "")
    correlation_in_library(indexed_name(entry$base, index), alike, on_cholesky_scale(entry))
  } else if (entry$base == "mass") {
    paste0("mass_at_", utils::tail(entry$indices[[1L]], 1L))
  } else if (several && (copula || (entry$base == "mu" && !entry$free))) {
    paste0(index, ".", entry$base)
  } else if (entry$base == "precision" && !entry$free) {
    paste0("root_precision[", index, "]")
  } else if (entry$base == "loading") {
    indexed_name("loading", c(index[1L], if (length(index) > 1L) sub("factor ", "", index[2L]) else "1"))
  } else if (entry$base %in% c("residual_sd", "residual_scale")) {
    indexed_name("unique_sd", index)
  } else if (entry$base == "scale") {
    indexed_name("sd", index)
  } else {
    indexed_name(entry$base, index)
  }
  list(key = sub(", ", ",", key, fixed = TRUE), component = component)
}

# The link of a parameter and the one that it has when nothing is written; NULL for those that cannot be chosen.
parameter_links <- function(entry, m) {
  d <- m@distrib
  index <- if (length(entry$indices) > 0L) entry$indices[[1L]][1L]
  if (S7::S7_inherits(d, copula_class)) {
    d <- d@values$margins[[match(index, response_columns(m@response))]]
  }
  if (entry$free || entry$base == "exponent" || d@name == "ordinal") {
    return(NULL)
  }
  while (entry$base == "mass" && is.null(d@values$link_mass)) {
    d <- d@values$distrib
  }
  if (entry$base == "mass") {
    return(list(link = d@values$link_mass, default = logit_link()))
  }
  d <- base_law(d)
  link <- d@links[[entry$base]]
  if (is.null(link)) {
    return(NULL)
  }
  default <- default_link(d@name, entry$base)
  list(link = link_of_response(link, index, default), default = default)
}

default_link <- function(law, parameter) {
  eval(formals(get(paste0(law, "_distrib"), mode = "function"))[[paste0("link_", parameter)]])
}

described_link <- function(link, default) {
  if (!is.null(link) && !identical(link, default)) describe_map(link)
}

describe_map <- function(map) {
  name <- sub("_transform$", "", map@name)
  numbers <- unlist(map@values)
  if (name == "bounded" && length(numbers) == 1L) {
    name <- paste0(names(numbers), "_bounded")
  }
  members(name = if (name == "rhobit") "atanh" else name, numbers = array_of(numbers))
}

# The value of a link at a number.
link_value <- function(link, x) {
  v <- link@values
  switch(
    link@name,
    identity = x,
    log = log(x),
    logit = stats::qlogis(x),
    probit = stats::qnorm(x),
    cauchit = tan(pi * (x - 0.5)),
    cloglog = log(-log1p(-x)),
    loglog = -log(-log(x)),
    inverse = 1 / x,
    inverse_sq = 1 / x^2,
    sqrt = sqrt(x),
    rhobit = atanh(x),
    power = x^v$power,
    softplus = log(expm1(v$sharpness * x)) / v$sharpness,
    bounded = if (is.null(v$upper)) {
      log(x - v$lower)
    } else if (is.null(v$lower)) {
      -log(v$upper - x)
    } else {
      log(x - v$lower) - log(v$upper - x)
    }
  )
}

# The number whose link is `eta`; an `eta` beyond the values of the link gives the end of the domain.
link_inverse <- function(link, eta) {
  v <- link@values
  switch(
    link@name,
    identity = eta,
    log = exp(eta),
    logit = stats::plogis(eta),
    probit = stats::pnorm(eta),
    cauchit = 0.5 + atan(eta) / pi,
    cloglog = -expm1(-exp(eta)),
    loglog = exp(-exp(-eta)),
    inverse = 1 / pmax(eta, 0),
    inverse_sq = 1 / sqrt(pmax(eta, 0)),
    sqrt = pmax(eta, 0)^2,
    rhobit = tanh(eta),
    power = pmax(eta, 0)^(1 / v$power),
    softplus = log1p(exp(-abs(v$sharpness * eta))) / v$sharpness + pmax(eta, 0),
    bounded = if (is.null(v$upper)) {
      v$lower + exp(eta)
    } else if (is.null(v$lower)) {
      v$upper - exp(-eta)
    } else {
      v$lower + (v$upper - v$lower) * stats::plogis(eta)
    }
  )
}

# The parameters that are held inside the law: those that are the same number in all the components.
held_in_law <- function(m) {
  table <- m@parameters
  held <- Filter(function(e) !is.null(e$held) && !e$free && !(e$base %in% c("mass", "exponent")), table)
  out <- list()
  for (e in held) {
    key <- parameter_place(e, m)$key
    copies <- Filter(function(o) parameter_place(o, m)$key == key, table)
    if (length(unique(lapply(copies, function(o) o$held))) == 1L) {
      out[[key]] <- if (e$base == "precision") sqrt(e$held) else e$held
    }
  }
  out
}

describe_parameters <- function(m, book) {
  in_law <- names(held_in_law(m))
  out <- list()
  weights <- list()
  transitions <- list()
  for (nm in names(m@parameters)) {
    entry <- m@parameters[[nm]]
    place <- parameter_place(entry, m)
    links <- parameter_links(entry, m)
    if (!is.null(entry$held) && place$key %in% in_law) {
      next
    }
    link <- if (!is.null(links)) described_link(links$link, links$default)
    book$equations[[nm]] <- if (entry$base == "weight") {
      paste0("component_", nm)
    } else if (entry$base == "transition") {
      paste0("transition[", paste(unlist(entry$indices), collapse = ", "), "]")
    } else if (is.null(place$component)) {
      place$key
    } else {
      indexed_name(place$key, place$component)
    }
    terms <- if (is.null(entry$held)) {
      describe_equation(m@equations[[nm]], nm, nm, book)
    } else {
      list(held_intercept(if (is.null(links)) entry$held else link_value(links$link, entry$held)))
    }
    if (entry$base == "precision" && !entry$free && !is_only_intercept(terms)) {
      no_description(paste0("the equation of `", nm, "`"), "`laplace_model()`")
    }
    described <- members(link = link, terms = terms)
    # the library integrates a constant in the location (`m` in some laws) when its role is not written
    constant <- is.null(link) && is_only_intercept(terms) && !(entry$base %in% c("mu", "m") && !is.null(book$role))
    if (entry$base == "weight") {
      if (!constant) weights[[entry$indices[[1L]]]] <- described
    } else if (entry$base == "transition") {
      if (!constant) {
        states <- as.integer(unlist(entry$indices))
        transitions[[length(transitions) + 1L]] <- c(list(from = states[1L], to = states[2L]), described)
      }
    } else if (!is.null(place$component)) {
      out[[place$key]]$components[[place$component]] <- described
    } else if (!constant) {
      out[[place$key]] <- described
    }
  }
  if (has_estimated_init(m@distrib)) {
    k <- seq_len(m@distrib@values$states)
    book$equations[paste0("init[", k, "]")] <- paste0("initial_state[", k, "]")
  }
  list(
    parameters = lapply(out, one_form_of_components),
    component_weight = if (length(weights) > 0L) list(components = weights),
    transitions = transitions
  )
}

# Copies with one form are written once: with coefficients of their own, or as the same equation.
one_form_of_components <- function(p) {
  if (length(p$components) < 2L || length(unique(unname(p$components))) > 1L) {
    return(p)
  }
  one <- p$components[[1L]]
  same_equation <- length(one$terms) == 1L && identical(one$terms[[1L]]$kind, "value")
  if (same_equation) one else c(list(per_component = TRUE), one)
}

# ---------------------------------------------------------------- equations

# The terms of an equation. `root` is the parameter of the distrib whose equation it is in.
describe_equation <- function(eq, path, root, book) {
  if (length(eq@same_as) > 0L) {
    return(list(value_term(eq@same_as)))
  }
  if (path == "mu" && book$model@distrib@name == "ordinal") {
    return(describe_comparisons(eq, path, root, book))
  }
  terms <- describe_terms(eq, eq@columns, eq@terms, path, root, book)
  if (!(path %in% book$read)) {
    return(terms)
  }
  book$values[[path]] <- terms
  list(value_term(path))
}

# An equation on `mu` gives each comparison coefficients of its own; what they have in common is a named value.
describe_comparisons <- function(eq, path, root, book) {
  own <- separate_columns(book$model@distrib, eq@columns)
  common <- describe_terms(eq, setdiff(eq@columns, own), eq@terms, path, root, book)
  if (length(common) > 0L) {
    book$values[[path]] <- common
  }
  c(describe_terms(eq, own, list(), path, root, book), if (length(common) > 0L) list(value_term(path)))
}

describe_terms <- function(eq, columns, terms, path, root, book) {
  full <- function(column) paste0(path, ":", column)
  book$tables[[path]] <- eq@data_columns
  in_columns <- function(names) names[vapply(names, function(nm) held_with(nm, eq@columns) %in% columns, logical(1))]
  # by the label of a coefficient, the name of the number that it is
  own <- book$by_label[startsWith(book$by_label, full(""))]
  labels <- c(Filter(function(first) first %in% book$by_label, eq@equal), as.list(stats::setNames(own, substring(own, nchar(full("")) + 1L))))
  labels <- labels[in_columns(names(labels))]
  shared <- Filter(function(col) !is.null(eq@equal[[col]]) || full(col) %in% book$first, setdiff(columns, names(labels)))
  holds <- eq@held[in_columns(names(eq@held))]
  first <- if ("(Intercept)" %in% setdiff(columns, shared)) {
    one <- if (is.null(holds[["(Intercept)"]])) constant_term(book) else held_intercept(holds[["(Intercept)"]])
    if (!is.null(labels[["(Intercept)"]])) one$shared_coefficients <- list(intercept = labels[["(Intercept)"]])
    list(one)
  }
  slope_labels <- labels[names(labels) != "(Intercept)"]
  # a column that is a combination of others is not in the table
  out <- names(eq@data_columns)[is.na(eq@data_columns)]
  plain <- setdiff(columns, c("(Intercept)", shared, out))
  linear <- if (length(plain) > 0L) {
    list(members(
      kind = "linear", columns = array_of(in_table(plain, eq@data_columns)),
      coefficient_holds = stats::setNames(holds, sub("^`(.*)`$", "\\1", names(holds)))[names(holds) != "(Intercept)"],
      shared_coefficients = stats::setNames(slope_labels, sub("^`(.*)`$", "\\1", names(slope_labels))),
      role = book$role
    ))
  }
  of_shared <- lapply(shared, function(col) {
    describe_shared_column(col, in_table(col, eq@data_columns), if (is.null(eq@equal[[col]])) full(col) else eq@equal[[col]], book)
  })
  rest <- lapply(terms, function(tm) {
    own <- full(tm@label)
    first <- tm@values$same_as
    if (!is.null(first)) {
      if (!(first %in% book$at_variables)) return(list(value_term(first)))
      again <- book$at_first[[first]]
      again$column <- tm@values$variables
      again$identifier <- tm@label
      book$terms[[term_key(equation_in_library(path, book), tm@label)]] <- own
      book$smooths[[own]] <- utils::modifyList(book$smooths[[first]], list(variables = tm@values$variables))
      return(list(again))
    }
    book$holders[[own]] <- if (own %in% book$read) own else equation_in_library(path, book)
    described <- describe_term(tm, own, root, book)
    if (!(tm@kind %in% c("offset", "reference")) && described[[1L]]$kind != "block_coordinate") {
      described[[1L]]$identifier <- tm@label
      book$terms[[term_key(book$holders[[own]], tm@label)]] <- own
    }
    if (own %in% book$at_variables) {
      described[[1L]]$shared_curve <- own
      book$at_first[[own]] <- described[[1L]]
    }
    if (!(own %in% book$read)) {
      return(described)
    }
    book$values[[own]] <- described
    list(value_term(own))
  })
  c(first, linear, of_shared, unlist(rest, recursive = FALSE))
}

# The column that a held coefficient belongs to: `sex` for `sexM`.
held_with <- function(name, columns) {
  if (name %in% columns) {
    return(name)
  }
  fits <- vapply(columns, function(col) grepl(paste0("^", column_pattern(col), "$"), without_spaces(name)), logical(1))
  columns[fits][1L]
}

# One coefficient in several places: a named value when it multiplies the same column, else a block of one coefficient
# without a law, multiplied by each column.
describe_shared_column <- function(column, in_data, name, book) {
  if (length(unique(book$columns[[name]])) == 1L) {
    book$values[[name]] <- list(
      if (column == "(Intercept)") {
        constant_term(book)
      } else {
        members(kind = "linear", columns = array_of(in_data), role = book$role)
      }
    )
    return(value_term(name))
  }
  book$blocks[[name]] <- members(size = 1, law = list(name = "flat"), role = book$role)
  coordinate_term(name, "1", in_data)
}

coordinate_term <- function(block, coordinate, column) {
  members(
    kind = "block_coordinate", block = block, coordinate = coordinate,
    multipliers = if (column != "(Intercept)") array_of(column)
  )
}

# A term as a list of terms of the library.
describe_term <- function(tm, name, root, book) {
  v <- tm@values
  switch(
    tm@kind,
    offset = list(list(kind = "offset", column = v$variable)),
    reference = list(describe_reference(v$references, root, book)),
    s = list(describe_smooth(tm, name, root, book)),
    te = list(c(
      list(kind = "tensor_smooth", columns = array_of(v$variables), margins = unname(lapply(v$smooths, describe_basis))),
      smooth_options(v, name, book),
      if (!v$anisotropic) list(common_to_margins = TRUE),
      members(role = book$role)
    )),
    random = describe_random_term(tm, name, root, book),
    penalized = list(describe_penalized_term(tm, name, book)),
    nl = list(describe_nonlinear(tm, name, root, book)),
    break_points = list(describe_break_point(tm, name, root, book)),
    gas = list(describe_recursion(tm, name, root, book))
  )
}

describe_reference <- function(text, root, book) {
  parameter <- referred_parameter(text, root, book$model)
  if (startsWith(text, "predictor_of(")) {
    return(value_term(parameter))
  }
  place <- parameter_place(book$model@parameters[[parameter]], book$model)
  members(
    kind = "parameter_value", parameter = place$key,
    component = if (!is.null(place$component)) as.integer(place$component)
  )
}

# ---------------------------------------------------------------- hyperparameters

# What is said of the hyperparameters of a term or of a block: held, tried at several values, or shared. `rename` gives
# their names in the library, which has the standard deviation of a random walk or of a known precision matrix, the only
# laws of coefficients with a `precision`.
hyper_settings <- function(v, owner, book, rename = identity, block = owner) {
  other <- rename
  rename <- function(nm) other(correlation_in_library(nm, names(v$params)))
  if (is.null(v$smooths)) note_hyper(v, owner, block, rename, book)
  own <- book$first[startsWith(book$first, paste0(owner, ":"))]
  own <- unique(substring(own, nchar(owner) + 2L))
  own <- own[!grepl(":", without_brackets(own), fixed = TRUE) & !(own %in% names(v$subformulas))]
  out <- list()
  for (nm in unique(c(names(v$params), names(v$hyper), names(v$path), names(v$equal), own))) {
    group <- if (nm %in% own) paste0(owner, ":", nm) else v$equal[[nm]]
    said <- if (nm %in% names(v$hyper)) {
      list(state = "hold", value = if (nm == "precision") 1 / sqrt(v$hyper[[nm]]) else v$hyper[[nm]])
    } else if (nm %in% names(v$path)) {
      n <- v$path[[nm]]
      # no value of these empties the term, so the data give no first value
      tried <- if (nm %in% c("alpha", "a", "gamma")) {
        list(values = array_of(shape_values(nm, n)))
      } else if (!is.null(v$candidates)) {
        list(values = array_of(v$candidates))
      } else {
        list(grid_from_data = list(count = n, ratio = v$min_ratio))
      }
      c(list(state = "candidates"), tried)
    } else if (!is.null(group)) {
      list(state = "estimate")
    }
    if (!is.null(said)) {
      shared <- !is.null(group) && said$state != "hold"
      out[[if (nm == "precision") "sd" else rename(nm)]] <- c(said, if (shared) list(shared = group))
    }
  }
  out
}

# The links of a law of coefficients that are not those of the library.
other_links <- function(d) {
  free <- setdiff(names(d@links), c(if (is_vector_distrib(d) || !is_positive_effect(d)) "mu", names(d@held)))
  d@links[free[!vapply(free, function(p) identical(d@links[[p]], default_link(d@name, p)), TRUE)]]
}

# The library takes them for a law of one number only.
refuse_other_links <- function(d, where) {
  links <- other_links(d)
  if (length(links) > 0L) no_description(paste0("the ", link_text(links[[1L]]), " of `", names(links)[1L], "`"), where)
}

held_settings <- function(held) lapply(as.list(held), function(value) list(state = "hold", value = value))

# The law of effects or of coefficients, `columns` being the names of the effects in R.
describe_law <- function(d, where, columns = NULL) {
  if (!is_vector_distrib(d)) {
    links <- lapply(other_links(d), describe_map)
    return(members(
      name = d@name, parameters = held_settings(distrib_held_values(d)), links = if (length(links)) links,
      transformed = if (!is.null(d@values$transformer)) describe_map(d@values$transformer)
    ))
  }
  refuse_other_links(d, where)
  # the location is 0 also when nothing is said
  members(
    name = vector_law_name(d), structure = describe_structure(d, columns, where),
    parameters = held_settings(d@held[names(d@held) != "mu"])
  )
}

vector_law_name <- function(d) {
  if (d@matrix[[1L]]@name %in% c("random_walk_matrix", "known_matrix")) {
    return("mvgaussian")  # these structures are precisions by themselves
  }
  name <- sub("_t", "", d@name, fixed = TRUE)
  s <- d@matrix[[1L]]
  if (s@name == "common_scale_matrix") s <- s@values$correlation
  # the library writes with the inverse a law whose zeros are there
  sub("1$", if (has_zeros_in_inverse(s)) "2" else "", name)
}

has_zeros_in_inverse <- function(s) s@name == "graph_matrix" && s@values$zeros_in_inverse

describe_correlation <- function(s, columns) {
  described <- list(name = paste0(sub("_matrix$", "", s@name), "_correlation"))
  if (s@name != "graph_matrix") {
    return(described)
  }
  described$edges <- lapply(s@values$edges, function(e) I(match(e, columns)))
  if (has_zeros_in_inverse(s)) list(name = "correlation_inverse", correlation = described) else described
}

describe_structure <- function(d, columns, where) {
  s <- d@matrix[[1L]]
  if (names(d@matrix) == "correlation") {
    return(list(name = "scaled", correlation = describe_correlation(s, columns)))
  }
  switch(
    s@name,
    common_scale_matrix = list(name = "common_scale", correlation = describe_correlation(s@values$correlation, columns)),
    factor_matrix = list(name = "factor", factors = s@values$factors),
    random_walk_matrix = list(name = "random_walk", order = s@values$order),
    known_matrix = list(name = "known_precision", matrix = where),
    list(name = sub("_matrix$", "", s@name))
  )
}

# ---------------------------------------------------------------- smooth terms

describe_basis <- function(s) {
  v <- s@values
  difference <- s@name == "pspline_smooth"
  members(
    basis = if (difference) "bspline" else sub("_smooth$", "", s@name),
    dimension = v$k,
    degree = v$degree,
    penalty = list(
      kind = if (difference) "difference" else "derivative", order = if (difference) v$diff else v$order
    ),
    range = if (!is.null(v$lower) || !is.null(v$upper)) list(v$lower, v$upper),
    period = v$period,
    origin = v$origin
  )
}

smooth_options <- function(v, name, book) {
  book$smooths[[name]] <- v[c("variables", "by", "anisotropic", "params")]
  members(
    by = v$by,
    common_to_levels = if (v$shared_hyper) TRUE,
    hyper = smoothing_settings(v, name, book)
  )
}

# The library numbers the smoothing parameters of a tensor product, and gives the curves of all the levels of `by` one
# setting: what is said of every level is said once.
smoothing_settings <- function(v, name, book) {
  of_library <- function(nms) {
    if (!v$anisotropic) {
      return(rep("lambda", length(nms)))
    }
    inside <- sub("^lambda\\[(.*)\\]$", "\\1", nms)
    paste0("lambda[", vapply(inside, function(i) {
      which(i == v$variables | startsWith(i, paste0(v$variables, ", ")))[1L]
    }, 1L), "]")
  }
  said <- hyper_settings(v, name, book)
  if (length(said) == 0L) {
    return(NULL)
  }
  place <- of_library(names(said))
  all_places <- of_library(names(v$params))
  lapply(split(said, place), function(of) {
    one <- unique(unname(of))
    if (length(one) != 1L || length(setdiff(names(v$params)[all_places == of_library(names(of)[1L])], names(of))) > 0L) {
      no_description("a smoothing parameter held or shared at one level of `by` only", paste0("term `", name, "`"))
    }
    one[[1L]]
  })
}

describe_smooth <- function(tm, name, root, book) {
  v <- tm@values
  basis <- describe_basis(v$smooths[[1L]])
  if (length(v$references) == 0L) {
    return(c(list(kind = "smooth", column = v$variables), basis, smooth_options(v, name, book), members(role = book$role)))
  }
  options <- smooth_options(v, name, book)
  book$smooths[[name]] <- c(book$smooths[[name]], list(
    references = v$references, parameter = referred_parameter(v$references, root, book$model),
    range = unlist(v$smooths[[1L]]@values[c("lower", "upper")])
  ))
  c(list(kind = "smooth_of", argument = list(describe_reference(v$references, root, book))), basis, options)
}

# ---------------------------------------------------------------- effects of groups

is_standard_gaussian <- function(d) d@name == "gaussian1" && identical(d@held, c(mu = 0))

is_plain_gaussian <- function(d) is_standard_gaussian(d) && length(other_links(d)) == 0L

describe_random_term <- function(tm, name, root, book) {
  v <- tm@values
  if (!is.null(v$block)) {
    path <- substr(name, 1L, nchar(name) - nchar(tm@label) - 1L)
    coordinates <- paste0(path, ":", v$columns)
    note_effects(v$block, coordinates, paste0(name, ":", v$columns), v$grouping, book)
    book$block_terms[[v$block]] <- c(
      book$block_terms[[v$block]], list(list(term = tm, name = name, root = root, coordinates = coordinates))
    )
    return(Map(coordinate_term, v$block, coordinates, v$columns, USE.NAMES = FALSE))
  }
  as_library <- function(x) sub("[(Intercept)]", "[1]", x, fixed = TRUE)
  columns <- sub("^\\(Intercept\\)$", "1", v$columns)
  random <- c(list(kind = "random", grouping = v$grouping, columns = array_of(columns)))
  note_effects(name, columns, paste0(name, ":", v$columns), v$grouping, book)
  if (length(v$subformulas) == 0L) {
    if (v$distrib_mode == "vector") {
      d <- v$distrib
      law <- describe_law(d, name, v$columns)
      gaussian <- identical(names(law), c("name", "structure")) && law$name == "mvgaussian"
      return(list(c(
        random, if (gaussian) law["structure"] else list(law = law),
        members(hyper = hyper_settings(v, name, book, as_library))
      )))
    }
    if (v$distrib_mode == "univariate" && is_standard_gaussian(v$distrib) &&
          (length(columns) > 1L || length(other_links(v$distrib)) == 0L)) {
      refuse_other_links(v$distrib, name)
      return(list(c(
        random, if (length(columns) > 1L) list(structure = list(name = "diagonal")),
        members(hyper = hyper_settings(v, name, book, function(x) sub("^sigma", "sd", as_library(x))))
      )))
    }
    if (length(columns) == 1L) {
      d <- if (v$distrib_mode == "list") v$distrib[[1L]] else v$distrib
      return(list(c(
        random, list(law = describe_law(d, name)), members(hyper = hyper_settings(v, name, book, function(x) sub("\\[.*$", "", x)))
      )))
    }
  }
  # an equation of a hyperparameter, or a law for each column, needs a block
  book$blocks[[name]] <- if (v$distrib_mode == "vector") {
    members(
      by = v$grouping, coordinates = lapply(columns, function(col) list(name = col)), law = describe_law(v$distrib, name, v$columns),
      hyper = c(hyper_settings(v, name, book, as_library), hyper_equations(v, name, root, book, as_library, name))
    )
  } else if (v$distrib_mode == "univariate" && (length(columns) == 1L || is_plain_gaussian(v$distrib))) {
    # the law of the term without equations, so that the library can compare the two models
    plain <- is_plain_gaussian(v$distrib)
    rename <- if (plain) function(x) sub("^sigma", "sd", as_library(x)) else function(x) sub("\\[.*$", "", x)
    members(
      by = v$grouping, coordinates = lapply(columns, function(col) list(name = col)),
      law = if (!plain) describe_law(v$distrib, name) else members(name = "mvgaussian", structure = if (length(columns) > 1L) list(name = "diagonal")),
      hyper = c(hyper_settings(v, name, book, rename), hyper_equations(v, name, root, book, rename, name))
    )
  } else {
    members(
      by = v$grouping, coordinates = coordinates_with_laws(tm, columns, name),
      hyper = coordinate_hyper(tm, name, root, columns, book, name)
    )
  }
  Map(coordinate_term, name, columns, v$columns, USE.NAMES = FALSE)
}

coordinates_with_laws <- function(tm, coordinates, where) {
  laws <- tm@values$distrib
  if (tm@values$distrib_mode == "univariate") {
    laws <- rep(list(laws), length(coordinates))
  } else if (length(laws) != length(coordinates)) {
    no_description("without the data, a list of distribs for the columns of a factor", where)
  }
  Map(function(nm, d) list(name = nm, law = describe_law(d, where)), coordinates, laws, USE.NAMES = FALSE)
}

# With a law for each coordinate, `sigma[time]` of a term is `time.sigma` in its block.
coordinate_hyper <- function(tm, name, root, coordinates, book, block, joined = function(nm, base) paste0(nm, ".", base)) {
  columns <- tm@values$columns
  rename <- function(nm) {
    base <- without_index(nm)
    index <- if (nm == base) columns[1L] else substr(nm, nchar(base) + 2L, nchar(nm) - 1L)
    at <- match(index, columns)
    joined(if (is.na(at)) index else coordinates[at], base)
  }
  c(hyper_settings(tm@values, name, book, rename, block), hyper_equations(tm@values, name, root, book, rename, block))
}

# `block` is the name of the block in the library.
hyper_equations <- function(v, owner, root, book, rename, block) {
  other <- rename
  rename <- function(nm) {
    numbered <- without_index(nm) == "covariance" || startsWith(v$params[[nm]], "Cholesky scale")
    other(correlation_in_library(nm, names(v$params), numbered))
  }
  out <- lapply(names(v$subformulas), function(nm) {
    book$equations[[paste0(owner, ":", nm)]] <- paste0(block, ".", rename(nm))
    list(terms = describe_equation(v$subformulas[[nm]], paste0(owner, ":", nm), root, book))
  })
  stats::setNames(out, vapply(names(v$subformulas), rename, character(1)))
}

describe_block <- function(b, book) {
  joined <- book$block_terms[[b$block]]
  own <- c(hyper_settings(b, b$block, book), hyper_equations(b, b$block, NULL, book, identity, b$block))
  if (b$whole) {
    coordinates <- lapply(unlist(lapply(joined, function(j) j$coordinates)), function(nm) list(name = nm))
    return(members(by = b$grouping, coordinates = coordinates, law = describe_law(b$distrib, b$block, b$columns), hyper = own))
  }
  d <- b$distrib
  if (!is.null(d@values$link_nu) && !identical(d@values$link_nu, log_link())) {
    no_description(paste0("the ", link_text(d@values$link_nu), " of `nu`"), paste0("block `", b$block, "`"))
  }
  laws <- lapply(joined, function(j) j$term@values)
  gaussian <- vapply(laws, function(v) {
    v$distrib_mode == "univariate" && is_standard_gaussian(v$distrib) && length(other_links(v$distrib)) == 0L
  }, TRUE)
  if (d@name == "gaussian_copula" && all(gaussian)) {
    # Gaussian effects joined by a Gaussian copula are a Gaussian vector, which the library has
    hyper <- lapply(joined, function(j) {
      coordinate_hyper(j$term, j$name, j$root, j$coordinates, book, b$block, function(nm, base) paste0("sd[", nm, "]"))
    })
    return(members(
      by = b$grouping,
      coordinates = lapply(unlist(lapply(joined, function(j) j$coordinates)), function(nm) list(name = nm)),
      law = list(
        name = if (has_zeros_in_inverse(d@values$correlation)) "mvgaussian2" else "mvgaussian",
        structure = list(name = "scaled", correlation = describe_correlation(d@values$correlation, b$columns))
      ),
      hyper = c(unlist(hyper, recursive = FALSE), held_settings(d@held), own)
    ))
  }
  members(
    by = b$grouping,
    coordinates = unlist(
      lapply(joined, function(j) coordinates_with_laws(j$term, j$coordinates, j$name)),
      recursive = FALSE
    ),
    coupling = describe_coupling(d, b$columns),
    hyper = c(
      unlist(
        lapply(joined, function(j) coordinate_hyper(j$term, j$name, j$root, j$coordinates, book, b$block)),
        recursive = FALSE
      ),
      held_settings(d@held),
      own
    )
  )
}

describe_coupling <- function(copula, columns) {
  list(
    name = if (copula@name == "gaussian_copula") "gaussian" else "student",
    correlation = describe_correlation(copula@values$correlation, columns)
  )
}

# ---------------------------------------------------------------- penalized terms

describe_penalized_term <- function(tm, name, book) {
  v <- tm@values
  joint <- if (!is.null(v$block)) book$model@blocks[[v$block]]
  settings <- if (is.null(joint)) {
    hyper_settings(v, name, book)
  } else {
    # both name them by the equations that the block joins, each with its own name of an equation
    hyper_settings(joint, joint$block, book, function(x) {
      inside <- sub("^[a-z]+\\[(.*)\\]$", "\\1", x)
      if (inside %in% names(book$equations)) sub("\\[.*", paste0("[", equation_in_library(inside, book), "]"), x) else x
    })
  }
  d <- if (is.null(joint)) v$distrib else joint$distrib
  law <- if (v$fn == "penalized") {
    describe_law(d, if (is.null(joint)) name else joint$block)
  } else {
    list(name = if (v$fn == "enet") "elastic_net" else v$fn)
  }
  if (length(unique(table(v$groups))) > 1L) {
    # the library has a law for each size of the groups, and theirs is one number
    owner <- if (is.null(joint)) name else joint$block
    for (p in names(settings)) {
      if (settings[[p]]$state != "hold" && is.null(settings[[p]]$shared)) settings[[p]]$shared <- paste0(owner, ":", p)
    }
  }
  law$parameters <- c(law$parameters, settings)
  members(
    kind = "penalized",
    columns = array_of(v$columns),
    law = Filter(length, law),
    groups = array_of(match(v$groups, unique(v$groups))),
    weights = array_of(v$penalty_weights),
    difference_order = if (v$diff > 0) v$diff,
    # the library subtracts the means of the columns where their origin changes the result
    centered = if (isTRUE(v$standardize)) TRUE,
    joined = v$block
  )
}

# ---------------------------------------------------------------- nonlinear terms

describe_nonlinear <- function(tm, name, root, book) {
  v <- tm@values
  positive <- if (!is.null(v$curve)) ready_curves[[v$curve$name]]$positive
  parameters <- lapply(names(v$subformulas), function(p) {
    default <- if (p %in% positive) log_link() else identity_link()
    note_part(name, p, p, book)
    members(
      name = p,
      link = described_link(v$links[[p]], default),
      start = if (p %in% names(v$start)) v$start[[p]],
      terms = describe_equation(v$subformulas[[p]], paste0(name, ":", p), root, book)
    )
  })
  if (!is.null(v$curve)) {
    return(list(kind = "curve", name = v$curve$name, columns = array_of(v$curve$data), parameters = parameters))
  }
  # a parameter of the distrib in the formula is a parameter of the formula that reads it
  taken <- all.vars(v$fn)
  read <- character(0)
  replace <- function(expr) {
    if (!is.call(expr)) {
      return(expr)
    }
    if (as.character(expr[[1L]])[1L] %in% c("predictor_of", "value_of")) {
      text <- read_reference(expr, name)$text
      if (!(text %in% names(read))) {
        read[[text]] <<- setdiff(paste0("value_", seq_len(length(read) + length(taken) + 1L)), c(taken, read))[1L]
      }
      return(as.name(read[[text]]))
    }
    as.call(lapply(expr, replace))
  }
  formula <- replace(v$fn[[2L]])
  of_read <- lapply(names(read), function(text) {
    list(name = read[[text]], terms = list(describe_reference(text, root, book)))
  })
  text <- paste(deparse(formula, width.cutoff = 500L, control = "digits17"), collapse = " ")
  list(kind = "formula", text = text, parameters = c(parameters, of_read))
}

describe_break_point <- function(tm, name, root, book) {
  v <- tm@values
  part <- c(psi = "position", gamma = "change", delta = if (v$fn == "jump") "change" else "jump")
  for (p in names(v$subformulas)) {
    note_part(name, p, paste0(part[[without_index(p)]], substring(p, nchar(without_index(p)) + 1L)), book)
  }
  equations <- function(base) {
    out <- lapply(seq_len(v$npsi), function(k) {
      p <- paste0(base, "[", k, "]")
      if (p %in% names(v$subformulas)) describe_equation(v$subformulas[[p]], paste0(name, ":", p), root, book)
    })
    Filter(length, stats::setNames(out, seq_len(v$npsi)))
  }
  # a position common to all the rows takes the role of its change
  role <- book$role
  if (!has_positions_of_groups(tm)) book$role <- NULL
  positions <- equations("psi")
  book$role <- role
  parts <- list(
    positions = positions,
    changes = equations(if (v$fn == "jump") "delta" else "gamma"),
    jumps = if (v$fn == "jseg") equations("delta")
  )
  said <- unlist(parts)
  of_kind <- function(pattern) unique(unname(said[grepl(pattern, names(said))]))
  by <- of_kind("(^|[.])(by|grouping)$")
  book$bends[[name]] <- list(
    variables = v$variable, groupings = by, others = setdiff(of_kind("(^|[.])columns?[0-9]*$"), c(by, v$variable, "1")),
    slope = if (isTRUE(v$linear)) paste0(root, ":", slope_column(tm))
  )
  do.call(members, c(
    list(
      kind = "break_point", column = v$variable, change = switch(v$fn, seg = "slope", jump = "jump", jseg = "slope_and_jump"),
      count = v$npsi
    ),
    parts
  ))
}

describe_recursion <- function(tm, name, root, book) {
  v <- tm@values
  key <- function(p) parameter_place(book$model@parameters[[p]], book$model)$key
  coefficients <- list()
  book$holders[[name]] <- key(root)  # the library names the parts of a recursion by the parameter
  for (p in setdiff(names(v$subformulas), c("omega", "init"))) {
    link <- described_link(v$links[[p]], identity_link())
    parts <- regmatches(p, regexec("^([a-z]+)\\[(.+), ([0-9]+)\\]$", p))[[1L]]
    in_library <- if (length(parts) == 0L) p else paste0(parts[2L], "[", key(parts[3L]), ", ", parts[4L], "]")
    note_part(name, p, paste0(in_library, if (!is.null(link)) ".k"), book)
    terms <- describe_equation(v$subformulas[[p]], paste0(name, ":", p), root, book)
    if (!is.null(link)) {
      # a coefficient takes a link as a formula of one parameter
      terms <- list(list(kind = "formula", text = "k", parameters = list(list(name = "k", link = link, terms = terms))))
    }
    if (!is_only_intercept(terms)) {
      coefficients[[in_library]] <- terms
    }
  }
  note_part(name, "init", "start", book)
  if (!is.null(v$subformulas$omega)) note_part(name, "omega", "step", book)
  common <- members(order = v$time, series = v$by, scaling = v$scaling, start = describe_start(v, name, root, book))
  if (!book$joint_gas) {
    return(c(
      list(kind = "score_driven", score_lags = v$p, state_lags = v$q), common, members(coefficients = coefficients)
    ))
  }
  lags <- function(own, cross) {
    all <- c(stats::setNames(own, key(root)), stats::setNames(cross, vapply(names(cross), key, character(1))))
    lapply(all, function(n) I(seq_len(n)))
  }
  omega <- v$subformulas$omega
  book$levels[[key(root)]] <- members(
    score_of = lags(v$p, v$p_cross),
    level_of = lags(v$q, v$q_cross),
    inside = if (!is.null(omega)) describe_equation(omega, paste0(name, ":omega"), root, book),
    coefficients = coefficients
  )
  book$recursions <- list(gas = c(common, list(levels = book$levels)))
  list(kind = "recursion_level", recursion = "gas", level = key(root))
}

describe_start <- function(v, name, root, book) {
  value <- v$init@values$value
  if (v$init@name == "stationary_init") {
    NULL
  } else if (v$init@name == "estimated_init") {
    list(kind = "free", terms = describe_equation(v$subformulas$init, paste0(name, ":init"), root, book))
  } else if (is.list(value)) {
    list(kind = "given", column = column_text(value))
  } else {
    list(kind = "free", terms = list(held_intercept(value)))
  }
}

# ---------------------------------------------------------------- the response and its law

# The member `response` of the description, without the distrib.
describe_columns <- function(r) {
  if (r@name == "columns") {
    if (all(names(response_roles(r)) == "y")) return(list(columns = array_of(response_columns(r))))
    return(list(kind = "joint", responses = lapply(responses_inside(r), describe_columns)))
  }
  columns <- lapply(r@values[setdiff(names(r@values), "exponent")], column_text)
  switch(
    r@name,
    column = list(columns = array_of(columns$y)),
    exact_response = c(list(columns = array_of(columns$y)), columns[names(columns) != "y"]),
    right_censored_response = c(list(kind = "right_censored"), columns),
    left_censored_response = c(list(kind = "left_censored"), columns),
    interval_censored_response = c(list(kind = "interval"), columns),
    box_cox_response = list(kind = "box_cox", column = columns$y),
    yeo_johnson_response = list(kind = "yeo_johnson", column = columns$y)
  )
}

describe_response <- function(m) {
  place <- describe_columns(m@response)
  size <- if (S7::S7_inherits(m@distrib, copula_class)) {
    for (d in m@distrib@values$margins) {
      if (!is.null(base_law(d)@size)) {
        no_description(paste0("the `size` of `", base_law(d)@name, "` in a copula"), "`laplace_model()`")
      }
    }
  } else {
    base_law(m@distrib)@size
  }
  if (identical(m@distrib@name, "multinomial")) {
    place$fields <- list(size = "(size)")
  } else if (!is.null(size)) {
    place$fields <- list(size = if (is.list(size)) column_text(size) else "(size)")
  }
  c(place, list(distrib = describe_distrib(m)))
}

describe_distrib <- function(m) {
  d <- m@distrib
  held <- held_in_law(m)
  if (S7::S7_inherits(d, copula_class)) {
    columns <- response_columns(m@response)
    margins <- Map(function(margin, column) {
      own <- held[startsWith(as.character(names(held)), paste0(column, "."))]
      names(own) <- substring(as.character(names(own)), nchar(column) + 2L)
      describe_univariate(margin, own)
    }, d@values$margins, columns, USE.NAMES = FALSE)
    return(members(
      name = "copula", parameters = held_settings(d@held), margins = margins, coupling = describe_coupling(d, columns)
    ))
  }
  if (is_vector_distrib(d)) {
    return(members(
      name = vector_law_name(d), parameters = held_settings(held),
      structure = describe_structure(d, response_columns(m@response), "`laplace_model()`")
    ))
  }
  if (d@name %in% c("multinomial", "dirichlet")) {
    return(members(
      name = d@name, parameters = held_settings(held), reference = reference_category(d, response_columns(m@response))
    ))
  }
  if (d@name == "ordinal") {
    ordlink <- d@values$ordlink
    type <- c(cumulative_ordlink = "cumulative", adjacent_ordlink = "adjacent", continuation_ordlink = "sequential")
    return(list(
      name = "ordinal",
      ordinal = list(
        type = type[[ordlink@name]], link = describe_map(ordlink@values$link), reverse = d@values$reverse
      )
    ))
  }
  describe_univariate(d, held)
}

describe_univariate <- function(d, held) {
  out <- members(name = base_law(d)@name, parameters = held_settings(held))
  while (!is.null(d@values$distrib)) {
    v <- d@values
    out <- c(out, switch(
      d@name,
      transformed = list(transformed = describe_map(v$transformer)),
      truncated = list(truncated = members(from = v$lower, to = v$upper)),
      inflated = ,
      adjusted = list(atoms = lapply(unname(v$at), function(point) list(kind = d@name, point = point))),
      mixture = list(components = members(
        kind = if (is.null(v$by)) "mixture" else "latent_classes", count = v$components, by = column_text(v$by)
      )),
      hidden_markov = list(components = members(
        kind = "hidden_states", count = v$states, order = column_text(v$time), series = column_text(v$by),
        initial = if (v$init@name == "estimated_init") "free"
      ))
    ))
    d <- v$distrib
  }
  out
}
