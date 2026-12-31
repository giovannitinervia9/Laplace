# The parameters of the distrib of a response are a table: a list of entries named as they are shown. `indices` has, for
# each index in the brackets, the spellings that are accepted, the one shown first. `free` marks a free coordinate or a
# logarithm of a ratio, which has no link of its own.
described_parameter <- function(base, link, lower, upper, indices = list(), meaning = "", free = FALSE, held = NULL) {
  list(
    base = base,
    indices = indices,
    link = link,
    lower = lower,
    upper = upper,
    meaning = meaning,
    free = free,
    held = held
  )
}

indexed_name <- function(base, indices) {
  if (length(indices) == 0L) base else paste0(base, "[", paste(indices, collapse = ", "), "]")
}

name_entries <- function(entries) {
  names(entries) <- vapply(
    entries,
    function(e) indexed_name(e$base, vapply(e$indices, function(i) i[1L], character(1))),
    character(1)
  )
  entries
}

add_index <- function(entry, value) {
  entry$indices <- c(entry$indices, list(as.character(value)))
  entry
}

with_held <- function(table, held) {
  for (nm in names(held)) {
    table[[nm]]$held <- held[[nm]]
  }
  table
}

held_names <- function(table) {
  names(Filter(function(e) !is.null(e$held), table))
}

is_signed_number <- function(expr) {
  is.numeric(expr) ||
    (is.call(expr) && length(expr) == 2L && as.character(expr[[1L]])[1L] %in% c("-", "+") && is.numeric(expr[[2L]]))
}

parameter_key <- function(expr) {
  if (!is.call(expr) || !identical(expr[[1L]], quote(`[`)) || !is.symbol(expr[[2L]])) {
    return(list(base = parameter_name(expr), indices = NULL))
  }
  indices <- vapply(
    seq_along(expr)[-(1:2)],
    function(i) {
      if (identical(expr[[i]], quote(expr = ))) {
        ""
      } else if (is.symbol(expr[[i]]) || is.character(expr[[i]])) {
        as.character(expr[[i]])
      } else if (is_signed_number(expr[[i]])) {
        format(eval(expr[[i]], baseenv()), digits = 15)
      } else {
        expr_text(expr[[i]])
      }
    },
    character(1)
  )
  list(base = as.character(expr[[2L]]), indices = indices)
}

key_of_name <- function(name) {
  expr <- tryCatch(str2lang(name), error = function(e) NULL)
  if (is.null(expr)) list(base = name, indices = NULL) else parameter_key(expr)
}

key_text <- function(key) {
  # an empty index is written `transition[1, ]` and `transition[, 3]`
  indexed_name(key$base, key$indices)
}

match_parameters <- function(key, table) {
  same_base <- Filter(function(e) e$base == key$base, table)
  if (is.null(key$indices)) {
    single <- Filter(function(e) length(e$indices) == 0L, same_base)
    return(names(if (length(single) > 0L) single else same_base))
  }
  fits <- function(e) {
    length(e$indices) == length(key$indices) &&
      all(mapply(function(given, accepted) given == "" || given %in% accepted, key$indices, e$indices))
  }
  names(Filter(fits, same_base))
}

parameter_candidates <- function(table) {
  unique(c(names(table), vapply(table, function(e) e$base, character(1))))
}

# The formula of each parameter: the one whose left side has more indices written wins.
assign_equations <- function(formulas, table, where, argument) {
  out <- list()
  left <- character(0)
  written <- integer(0)
  seen <- character(0)
  clash <- list()
  for (f in formulas) {
    key <- parameter_key(f[[2L]])
    shown <- key_text(key)
    if (shown %in% seen) {
      stop_laplace("conflict", paste0("`", shown, "` has two equations."), where = where, argument = argument)
    }
    seen <- c(seen, shown)
    targets <- match_parameters(key, table)
    if (length(targets) == 0L) {
      unknown_name(shown, parameter_candidates(table), where, argument = argument)
    }
    free_targets <- setdiff(targets, held_names(table))
    if (length(free_targets) == 0L) {
      stop_laplace(
        code = "conflict",
        sentence = paste0("`", shown, "` is held at a value and cannot have an equation."),
        where = where,
        argument = argument
      )
    }
    n <- sum(nzchar(key$indices))
    for (t in free_targets) {
      if (is.null(out[[t]]) || n > written[[t]]) {
        out[[t]] <- f
        left[[t]] <- shown
        written[[t]] <- n
        clash[[t]] <- NULL
      } else if (n == written[[t]]) {
        clash[[t]] <- c(left[[t]], shown)
      }
    }
  }
  if (length(clash) > 0L) {
    pair <- clash[[1L]]
    stop_laplace(
      code = "conflict",
      sentence = paste0(
        "`", names(clash)[1L], "` has two equations: those of `", pair[1L], "` and of `", pair[2L], "`."
      ),
      where = where,
      argument = argument
    )
  }
  out
}

hold_parameters <- function(table, values, where) {
  out <- numeric(0)
  for (nm in names(values)) {
    key <- key_of_name(nm)
    targets <- match_parameters(key, table)
    if (length(targets) == 0L) {
      unknown_name(key_text(key), parameter_candidates(table), where, argument = "values")
    }
    for (t in targets) {
      if (t %in% c(names(out), held_names(table))) {
        stop_laplace("conflict", paste0("`", t, "` is already held."), where = where, argument = "values")
      }
      check_domain(t, values[[nm]], table[[t]]$lower, table[[t]]$upper, where)
      out[[t]] <- values[[nm]]
    }
  }
  out
}

base_law <- function(distrib) {
  while (!is.null(distrib@values$distrib)) {
    distrib <- distrib@values$distrib
  }
  distrib
}

# The parameters of a distrib of one response.
distrib_parameters <- function(distrib) {
  v <- distrib@values
  table <- switch(
    distrib@name,
    transformed = ,
    truncated = distrib_parameters(v$distrib),
    inflated = ,
    adjusted = c(distrib_parameters(v$distrib), mass_parameters(distrib)),
    mixture = c(component_copies(v$distrib, v$components), weight_parameters(v$components)),
    hidden_markov = c(component_copies(v$distrib, v$states), transition_parameters(v$states)),
    ordinal = list(ordinal_parameter(distrib)),
    univariate_parameters(distrib)
  )
  with_held(name_entries(table), distrib@held)
}

univariate_parameters <- function(distrib) {
  info <- univariate_laws[[distrib@name]]$parameters
  lapply(
    names(info),
    function(p) {
      described_parameter(p, link_text(distrib@links[[p]]), info[[p]]$lower, info[[p]]$upper, meaning = info[[p]]$meaning)
    }
  )
}

mass_parameters <- function(distrib) {
  at <- distrib@values$at
  one <- length(at) == 1L
  what <- if (distrib@name == "inflated") "probability added at " else "probability of "
  lapply(
    seq_along(at),
    function(i) {
      value <- format(at[[i]], digits = 15)
      described_parameter(
        "mass",
        if (one) link_text(distrib@values$link_mass) else paste0("log ratio to the ", distrib@values$distrib@name, " part"),
        if (one) 0 else -Inf,
        if (one) 1 else Inf,
        indices = list(c(names(at)[i], value)),
        meaning = paste0(what, value),
        free = !one
      )
    }
  )
}

component_copies <- function(distrib, n) {
  unlist(
    lapply(unname(distrib_parameters(distrib)), function(e) lapply(seq_len(n), function(k) add_index(e, k))),
    recursive = FALSE
  )
}

weight_parameters <- function(n) {
  lapply(
    seq_len(n - 1L),
    function(k) {
      described_parameter(
        "weight", paste0("log ratio to component ", n), -Inf, Inf,
        indices = list(as.character(k)), meaning = paste0("probability of component ", k), free = TRUE
      )
    }
  )
}

transition_parameters <- function(n) {
  pairs <- expand.grid(k = seq_len(n), j = seq_len(n))
  pairs <- pairs[pairs$j != pairs$k, ]
  Map(
    function(j, k) {
      described_parameter(
        "transition", paste0("log ratio to staying in state ", j), -Inf, Inf,
        indices = list(as.character(j), as.character(k)),
        meaning = paste0("probability of going from state ", j, " to state ", k),
        free = TRUE
      )
    },
    pairs$j, pairs$k
  )
}

# Entries from the names and link texts that matrix_parameters() and correlation_parameters() give.
matrix_entries <- function(texts, columns) {
  pairs <- column_pairs(columns)
  names(pairs) <- sub("^cor", "", pair_names(columns))
  lapply(
    names(texts),
    function(nm) {
      base <- sub("\\[.*$", "", nm)
      inside <- if (nm == base) character(0) else substr(nm, nchar(base) + 2L, nchar(nm) - 1L)
      of_pair <- paste0("[", inside, "]")
      correlation <- base %in% c("cor", "precision_correlation")
      indices <- if ((correlation || base %in% c("covariance", "precision")) && any(of_pair %in% names(pairs))) {
        columns[pairs[[of_pair]]]
      } else if (correlation && length(inside) > 0L) {
        # `cor[lag 1]` is `cor[lag1]` or `cor[1]` on the left of a formula
        list(c(inside, sub(" ", "", inside), sub("lag ", "", inside)))
      } else if (base == "loading") {
        # with several factors `loading[a, factor 1]`, which is `loading[a, factor1]` or `loading[a, 1]` in a formula
        number <- regmatches(inside, regexpr("[0-9]+$", inside))
        if (!grepl(", factor [0-9]+$", inside)) {
          inside
        } else {
          list(sub(", factor [0-9]+$", "", inside), c(paste0("factor ", number), paste0("factor", number), number))
        }
      } else {
        inside
      }
      free <- startsWith(texts[[nm]], "Cholesky scale") ||
        (correlation && length(inside) > 0L && length(columns) > 2L)
      positive <- base %in% c("sd", "residual_sd", "scale", "residual_scale", "precision") || (base == "loading" && texts[[nm]] == "log link")
      described_parameter(
        base, texts[[nm]],
        lower = if (free) -Inf else if (positive) 0 else if (base == "cor") -1 else -Inf,
        upper = if (!free && base == "cor") 1 else Inf,
        indices = as.list(indices),
        free = free
      )
    }
  )
}

on_cholesky_scale <- function(entry) startsWith(entry$link, "Cholesky scale")

# The parameters of a vector distrib, `columns` being the names of the responses.
vector_parameters <- function(distrib, columns) {
  shape <- function(p, meaning = "") described_parameter(p, link_text(distrib@links[[p]]), 0, Inf, meaning = meaning)
  table <- if (is_vector_distrib(distrib)) {
    c(
      lapply(
        columns,
        function(col) {
          lnk <- link_of_response(distrib@links$mu, col, identity_link())
          described_parameter("mu", link_text(lnk), -Inf, Inf, indices = list(col))
        }
      ),
      matrix_entries(matrix_parameters(distrib, columns), columns),
      lapply(intersect(c("nu", "beta"), names(distrib@links)), shape)
    )
  } else {
    reference <- reference_category(distrib, columns)
    c(
      lapply(
        setdiff(columns, reference),
        function(col) described_parameter("mu", ratio_to_reference(reference), -Inf, Inf, indices = list(col), free = TRUE)
      ),
      if (distrib@name == "dirichlet") list(shape("phi"))
    )
  }
  with_held(name_entries(table), distrib@held)
}

margin_parameters <- function(copula, columns) {
  margins <- copula@values$margins
  table <- unlist(
    lapply(
      seq_along(margins),
      function(j) lapply(unname(distrib_parameters(margins[[j]])), add_index, value = columns[j])
    ),
    recursive = FALSE
  )
  bases <- vapply(table, function(e) e$base, character(1))
  name_entries(table[order(match(bases, unique(bases)))])
}

copula_parameters <- function(copula, columns) {
  table <- matrix_entries(correlation_parameters(copula@values$correlation, columns), columns)
  if (!is.null(copula@values$link_nu)) {
    table <- c(table, list(described_parameter("nu", link_text(copula@values$link_nu), 0, Inf)))
  }
  with_held(name_entries(table), copula@held)
}

response_parameters <- function(response, distrib) {
  columns <- response_columns(response)
  if (is.null(columns)) {
    table <- distrib_parameters(distrib)
  } else if (S7::S7_inherits(distrib, copula_class)) {
    table <- margin_parameters(distrib, columns)
  } else {
    table <- vector_parameters(distrib, columns)
  }
  if (response@name %in% transformed_responses) {
    table$exponent <- described_parameter("exponent", "identity link", -Inf, Inf, held = response@values$exponent)
  }
  table
}
