# The columns that the terms read. A term is rewritten with the data: its columns are those of the table, one for each
# level or contrast of a factor, and its hyperparameters have the names that depend on them.

# ---------------------------------------------------------------- what a model reads

# Every variable that a model names, as a list of
#   name, kind   the variable, and what it must be: "response", "numbers", "factor", "by" (a factor or numbers) or
#                "variable" (of a formula)
#   where, env   the place, for the messages, and the environment of the formula
model_reads <- function(m) {
  out <- list()
  add <- function(kind, names, where, env = emptyenv()) {
    for (nm in names) out[[length(out) + 1L]] <<- list(name = nm, kind = kind, where = where, env = env)
  }
  add_formula <- function(f, where) add("variable", all.vars(f), where, environment(f))
  add("response", unique(unlist(response_roles(m@response))), "`response`")
  law_reads <- function(d) {
    while (!is.null(d)) {
      add("numbers", c(if (is.list(d@size)) column_text(d@size), column_text(d@values$time)), "`distrib`")
      add("factor", column_text(d@values$by), "`distrib`")
      d <- d@values$distrib
    }
  }
  if (S7::S7_inherits(m@distrib, copula_class)) {
    lapply(m@distrib@values$margins, law_reads)
  } else {
    law_reads(m@distrib)
  }
  walk_model(
    m,
    on_equation = function(eq, paths) {
      add_formula(eq@linear, paste0("equation of `", paths[1L], "`"))
      eq
    },
    on_term = function(tm, paths) {
      v <- tm@values
      where <- paste0("term `", paths[1L], "`")
      switch(
        tm@kind,
        offset = ,
        break_points = add("numbers", v$variable, where),
        s = ,
        te = {
          if (length(v$references) == 0L) add("numbers", v$variables, where)
          add("by", v$by, where)
        },
        random = {
          add("factor", v$grouping_columns, where)
          add_formula(v$formula, where)
        },
        penalized = add_formula(v$formula, where),
        nl = add("numbers", if (is.null(v$curve)) v$data else unname(v$curve$data), where),
        gas = {
          start <- v$init@values
          add("numbers", c(v$time, if (is.list(start$value)) column_text(start$value)), where)
          add("factor", v$by, where)
        }
      )
      tm
    },
    on_block = function(b, paths) b
  )
  out
}

# ---------------------------------------------------------------- one variable

what_it_is <- function(x) {
  if (inherits(x, "Matrix")) "a sparse matrix" else if (is.matrix(x)) "a matrix" else if (is.factor(x)) "a factor" else "a vector"
}

# Puts a variable of numbers in the table.
add_numbers <- function(name, book, where) {
  x <- book$read[[name]]
  if (is.factor(x) || !is.null(dim(x)) || inherits(x, "Matrix")) {
    stop_laplace(
      "invalid_value", paste0("`", name, "` is ", what_it_is(x), ", and must be a column of numbers."),
      where = where, argument = "data"
    )
  }
  x <- as_numbers(x)
  check_finite(x, name, where)
  add_column(book, name, x, list(variables = name))
}

# Puts a factor in the table, or the combinations of several that are in the data, and gives its name there. `closed`: new
# rows cannot have other levels.
add_factor <- function(names, book, where, closed = FALSE) {
  key <- paste(names, collapse = ":")
  if (is.null(book$groupings[[key]])) {
    x <- grouping_of(names, book, where)
    recipe <- list(variables = names, levels = levels(x), closed = FALSE)
    book$groupings[[key]] <- add_column(book, key, x, recipe)
  }
  name <- book$groupings[[key]]
  if (closed) book$recipes[[name]]$closed <- TRUE
  name
}

grouping_of <- function(names, book, where) {
  parts <- lapply(names, function(nm) as_grouping(book$read[[nm]], nm, where))
  x <- parts[[1L]]
  if (length(parts) > 1L) {
    code <- (as.integer(x) - 1) * nlevels(parts[[2L]]) + as.integer(parts[[2L]])
    first <- which(!duplicated(code))
    first <- first[order(code[first])]
    labels <- paste0(x[first], ":", parts[[2L]][first])
    if (anyDuplicated(labels)) {
      stop_laplace(
        "conflict", paste0("two levels of `", paste(names, collapse = ":"), "` would be called `", labels[anyDuplicated(labels)], "`."),
        "Take the `:` out of the levels.", where, "data"
      )
    }
    x <- structure(match(code, code[first]), levels = labels, class = "factor")
  }
  x
}

# A factor as it is; TRUE and FALSE, dates and whole numbers have a level for each value.
as_grouping <- function(x, name, where) {
  refuse <- function(sentence) stop_laplace("invalid_value", paste0("`", name, "` ", sentence), where = where, argument = "data")
  if (is.factor(x)) {
    return(x)
  }
  if (!is.null(dim(x)) || inherits(x, "Matrix")) {
    refuse(paste0("is ", what_it_is(x), ", and must be a factor, text or whole numbers."))
  }
  if (inherits(x, c("Date", "POSIXct")) || is.logical(x)) {
    return(factor(x))
  }
  x <- as_numbers(x)
  check_finite(x, name, where)
  if (any(x != round(x))) {
    refuse("gives the groups, so it must be a factor, text or whole numbers.")
  }
  values <- sort(unique(x))
  factor(x, levels = values, labels = format(values, scientific = FALSE, trim = TRUE))
}

# ---------------------------------------------------------------- names that the data make

# Gives to what is said of the hyperparameters of a term or block the names that they have with the data. A name without
# brackets is that of all the copies, and one whose brackets have a column of the formula is that of all its columns.
# `made` has the indices of each of these columns, `new` the parameters.
hyper_with_data <- function(v, new, made, path, where, book) {
  key <- without_spaces(new)
  targets <- function(nm) {
    base <- without_index(nm)
    exact <- key == without_spaces(nm)
    if (any(exact)) {
      return(new[exact])
    }
    of <- if (nm == base) {
      new[without_index(new) == base]
    } else if (base == "cor") {
      # the only pair, under the names that its columns have with the data
      if (sum(without_index(new) == base) == 1L) new[without_index(new) == base]
    } else {
      intersect(new, paste0(base, "[", made[[substr(nm, nchar(base) + 2L, nchar(nm) - 1L)]], "]", recycle0 = TRUE))
    }
    if (length(of) == 0L) {
      unknown_name(nm, new, where)
    }
    of
  }
  # an equation without brackets is also for the parameters that only the data tell
  for (base in names(v$for_all)) {
    own <- v$subformulas[v$for_all[[base]]]
    one <- own[[1L]]
    if (length(unique(lapply(own, function(eq) list(eq@held, eq@equal)))) > 1L) {
      one@held <- one@equal <- list()
    }
    # the pairs of columns can be others with the data
    if (base == "cor" && length(unique(lapply(own, function(eq) list(eq@held, eq@equal)))) == 1L) {
      v$subformulas[v$for_all[[base]]] <- NULL
    }
    v$subformulas[[base]] <- one
  }
  v$for_all <- NULL
  for (field in c("hyper", "equal", "subformulas")) {
    x <- v[[field]]
    if (length(x) == 0L) {
      next
    }
    to <- lapply(names(x), targets)
    out <- x[rep(seq_along(x), lengths(to))]
    # what is said of one copy comes after what is said of all, and is kept
    single <- rep(without_spaces(names(x)) %in% key, lengths(to))
    names(out) <- unlist(to)
    out <- out[order(single)]
    out <- out[!duplicated(names(out), fromLast = TRUE)]
    out <- out[order(match(names(out), new))]
    if (field == "subformulas") {
      out <- Map(function(eq, nm) {
        eq@parameter <- nm
        eq
      }, out, names(out))
    }
    v[[field]] <- out
  }
  # the names by which others are equal to one of these
  own <- book$first[startsWith(book$first, paste0(path, ":"))]
  own <- substring(own, nchar(path) + 2L)
  lapply(own[!grepl(":", without_brackets(own), fixed = TRUE)], targets)
  v
}

# ---------------------------------------------------------------- terms

term_with_data <- function(tm, path, contrasts, book) {
  where <- paste0("term `", path, "`")
  v <- tm@values
  tm@values <- switch(
    tm@kind,
    s = ,
    te = smooth_with_data(v, path, where, book),
    random = random_with_data(v, tm@label, path, where, contrasts, book),
    penalized = penalized_with_data(v, path, where, contrasts, book),
    gas = {
      if (!is.null(v$by)) v$by <- add_factor(v$by, book, where)
      if (is.null(v$time)) v$time <- add_row_number(book)
      v
    },
    v
  )
  tm
}

smooth_with_data <- function(v, path, where, book) {
  new <- names(v$params)
  made <- list()
  if (!is.null(v$by)) {
    x <- book$read[[v$by]]
    if (is.factor(x) || is.logical(x)) {
      if (length(v$references) > 0L) {
        stop_laplace(
          "not_available", paste0("a curve of `", v$variables, "` for each level of `", v$by, "` is not in this version."),
          paste0("Add to the data a column of 0 and 1 for each level, and write a term for each: `s(", v$variables, ", by = <column>)`."), where, "by"
        )
      }
      v$by <- add_factor(v$by, book, where, closed = TRUE)
      if (!v$shared_hyper) {
        levels <- levels(book$columns[[v$by]])
        made <- lapply(stats::setNames(nm = v$variables), function(nm) paste0(nm, ", ", levels))
        # the numbers of a level together
        new <- if (v$anisotropic) paste0("lambda[", t(do.call(cbind, made)), "]") else paste0("lambda[", levels, "]")
      }
    } else {
      add_numbers(v$by, book, where)
      v$shared_hyper <- FALSE  # there is one curve
    }
  }
  v <- hyper_with_data(v, new, made, path, where, book)
  v$params <- stats::setNames(rep("", length(new)), new)
  v
}

# The laws in which the place of a coefficient among the others counts.
has_places <- function(d) {
  s <- if (S7::S7_inherits(d, distrib_class) && is_vector_distrib(d)) d@matrix[[1L]]
  if (!is.null(s) && s@name == "common_scale_matrix") {
    s <- s@values$correlation
  }
  !is.null(s) && s@name %in% c("ar1_matrix", "toeplitz_matrix", "random_walk_matrix", "known_matrix")
}

random_with_data <- function(v, label, path, where, contrasts, book) {
  refuse <- function(sentence, remedy = NULL, argument = NULL) {
    stop_laplace("invalid_value", sentence, remedy, where, argument)
  }
  v$grouping <- add_factor(v$grouping_columns, book, where)
  made <- formula_columns(v$formula, where, contrasts, book, places = if (has_places(v$distrib)) path)
  # each column of a factor is a column of the table, whose name is that of its effect
  for (j in seq_along(made$names)[names(made$names) != "(Intercept)"]) {
    values <- made$values[[names(made$names)[j]]]
    nms <- made$names[[j]]
    if (is.null(dim(values))) {
      nms <- made$names[[j]] <- as.character(str2lang(nms))
    }
    for (k in seq_along(nms)) {
      recipe <- if (is.null(dim(values))) {
        list(variables = nms)
      } else {
        list(formula = where, label = names(made$names)[j], columns = k, single = TRUE)
      }
      if (add_column(book, nms[k], if (is.null(dim(values))) values else as.vector(values[, k]), recipe) != nms[k]) {
        stop_laplace(
          "conflict", paste0("two different columns would be called `", nms[k], "`."), "Rename one of the variables.",
          where, "data"
        )
      }
    }
  }
  v$columns <- unlist(made$names, use.names = FALSE)
  n <- length(v$columns)
  if (v$distrib_mode == "univariate" && n > 1L && !("distrib" %in% v$given) && is.null(v$correlated) && is.null(v$block)) {
    v$distrib_mode <- "vector"  # the law of several columns when none is given
    v$distrib <- prepare_effect_vector(mvgaussian1_distrib(), where)
  }
  if (v$distrib_mode == "vector" && n == 1L) {
    refuse(
      paste0("its distrib is for several columns, and there is one column only, `", v$columns, "`."),
      "Leave out `correlated`, or give a univariate distrib."
    )
  }
  if (v$distrib_mode == "list" && length(v$distrib) != n) {
    refuse(
      paste0("`distrib` has ", counted(length(v$distrib), "distrib"), " for ", counted(n, "column"), ", ", quoted(v$columns), "."),
      argument = "distrib"
    )
  }
  if (!is.null(v$block)) {
    equation <- substr(path, 1L, nchar(path) - nchar(label) - 1L)
    book$coordinates[[v$block]] <- c(book$coordinates[[v$block]], paste0(equation, ":", v$columns))
    book$block_grouping[[v$block]] <- v$grouping
  }
  if (v$distrib_mode == "vector") check_matrix_columns(v$distrib@matrix[[1L]], v$columns)
  pinfo <- random_effect_parameters(v$distrib_mode, v$distrib, v$columns, FALSE)
  v <- hyper_with_data(v, names(pinfo$links), made$names, path, where, book)
  for (nm in names(v$subformulas)) {
    book$within[[paste0(path, ":", nm)]] <- v$grouping
  }
  with_parameters(v, pinfo)
}

with_parameters <- function(v, pinfo) {
  v$params <- pinfo$links
  v[c("domains", "level_links", "level_domains")] <- pinfo[c("domains", "level_links", "level_domains")]
  v
}

counted <- function(n, what, several = paste0(what, "s")) paste(n, if (n == 1L) what else several)

penalized_with_data <- function(v, path, where, contrasts, book) {
  refuse <- function(argument, ...) stop_laplace("invalid_value", paste0(...), where = where, argument = argument)
  made <- formula_columns(
    v$formula, where, contrasts, book, sparse = TRUE, places = if (is.null(v$groups) && has_places(v$distrib)) path
  )
  v$columns <- unname(add_made(made, book, where))
  made$names[["(Intercept)"]] <- NULL
  columns <- unlist(made$names, use.names = FALSE)
  n <- length(columns)
  for (argument in c("penalty_weights", "groups")) {
    given <- length(v[[argument]])
    if (given > 0L && given != n) {
      refuse(
        argument, "`", argument, "` has ", counted(given, if (argument == "groups") "value" else "number"), " for ",
        counted(n, "column"), "."
      )
    }
  }
  if (v$standardize) {
    s <- unlist(lapply(made$values, column_sd))
    if (any(s == 0)) {
      stop_laplace(
        "invalid_value",
        paste0(quoted(columns[s == 0]), if (sum(s == 0) == 1L) " has" else " have", " the same value in every row."),
        "Take it out, or write `standardize = FALSE`.", where, "data"
      )
    }
    v$penalty_weights <- if (is.null(v$penalty_weights)) s else v$penalty_weights * s
  }
  if (v$fn == "penalized" && is.null(v$block) && is_vector_distrib(v$distrib)) {
    size <- table(v$groups)
    if (length(unique(size)) > 1L) {
      refuse("groups", "`groups` must give each group the same number of columns, because `distrib` has one value for each column of a group.")
    }
    coordinates <- if (is.null(v$groups)) columns else as.character(seq_len(size[[1L]]))
    pinfo <- random_effect_parameters("vector", v$distrib, coordinates, FALSE)
    v <- with_parameters(hyper_with_data(v, names(pinfo$links), made$names, path, where, book), pinfo)
    levels <- made$places
    book$matrices[[path]] <- known_matrix_of(v$distrib, coordinates, if (length(levels) == n) levels, where)
  }
  v
}

# The standard deviation of each column, that of sd().
column_sd <- function(x) {
  if (is.null(dim(x)) && !inherits(x, "Matrix")) {
    return(stats::sd(x))
  }
  if (is.matrix(x)) {
    return(vapply(seq_len(ncol(x)), function(j) stats::sd(x[, j]), 1))
  }
  n <- attr(x, "Dim")[1L]
  starts <- attr(x, "p")
  vapply(seq_len(length(starts) - 1L), function(j) {
    u <- attr(x, "x")[seq_len(starts[j + 1L] - starts[j]) + starts[j]]
    center <- sum(u) / n
    sqrt((sum((u - center)^2) + (n - length(u)) * center^2) / (n - 1))
  }, 1)
}

# The matrix of known_matrix() with its rows in the order of the coefficients. They are matched by the names of the
# coefficients or by the `levels` of a factor that stands alone; without names, by their place.
known_matrix_of <- function(d, coefficients, levels, where) {
  s <- d@matrix[[1L]]
  if (s@name != "known_matrix") {
    return(NULL)
  }
  x <- s@values$matrix
  refuse <- function(...) stop_laplace("invalid_value", paste0("`known_matrix()`: ", ...), where = where, argument = "distrib")
  if (nrow(x) != length(coefficients)) {
    refuse("the matrix has ", counted(nrow(x), "row"), ", and the term has ", counted(length(coefficients), "coefficient"), ".")
  }
  own <- rownames(x)
  if (is.null(own)) {
    own <- colnames(x)
  } else if (!is.null(colnames(x)) && !identical(own, colnames(x))) {
    refuse("the rows and the columns of the matrix have different names.")
  }
  if (!is.null(own)) {
    names <- if (!is.null(levels) && !setequal(own, coefficients)) levels else coefficients
    unknown <- setdiff(own, names)
    if (length(unknown) > 0L || anyDuplicated(own)) {
      refuse(
        if (length(unknown) > 0L) paste0("the row ", quoted(unknown[1L]), " is not one of ") else "two rows have the same name; the names must be ",
        quoted(names), "."
      )
    }
    at <- match(names, own)
    x <- x[at, at, drop = FALSE]
  }
  dimnames(x) <- list(coefficients, coefficients)
  x
}

# ---------------------------------------------------------------- blocks and distribs

block_with_data <- function(b, book) {
  where <- paste0("block `", b$block, "`")
  if (b$kind == "random") {
    columns <- book$coordinates[[b$block]]
    if (length(columns) == 1L) {
      stop_laplace("invalid_value", "it has one column only.", where = where)
    }
    b$grouping <- book$block_grouping[[b$block]]
    check_matrix_columns(if (b$whole) b$distrib@matrix[[1L]] else b$distrib@values$correlation, columns)
    pinfo <- random_block_parameters(b$distrib, b$whole, columns, FALSE)
    b$columns <- columns
    b <- with_parameters(hyper_with_data(b, names(pinfo$links), list(), b$block, where, book), pinfo)
    for (nm in names(b$subformulas)) {
      book$within[[paste0(b$block, ":", nm)]] <- b$grouping
    }
  } else if (b$kind == "penalized") {
    book$matrices[[b$block]] <- known_matrix_of(b$distrib, b$equations, NULL, where)
  }
  b
}

# The columns of a law of components, by their names in the table.
distrib_with_data <- function(d, book) {
  if (S7::S7_inherits(d, copula_class)) {
    return(d)
  }
  by <- column_text(d@values$by)
  if (!is.null(by)) {
    d@values$by$expression <- as.name(add_factor(by, book, "`distrib`"))
  }
  if (d@name == "hidden_markov" && is.null(d@values$time)) {
    d@values$time <- list(expression = as.name(add_row_number(book)))
  }
  if (!is.null(d@values$distrib)) {
    d@values$distrib <- distrib_with_data(d@values$distrib, book)
  }
  d
}

# The column that orders the rows of a series when no `time` was given.
add_row_number <- function(book) add_column(book, "(row)", as.double(seq_len(book$rows)), list(row_number = TRUE))

# The variables of an equation that has one value for each level must not change inside a level.
check_within <- function(path, columns, grouping, book) {
  g <- book$columns[[grouping]]
  first <- match(seq_len(nlevels(g)), as.integer(g))[as.integer(g)]
  for (nm in names(columns)[!is.na(columns)]) {
    x <- book$columns[[columns[[nm]]]]
    changes <- if (is.matrix(x)) rowSums(x != x[first, , drop = FALSE]) > 0 else x != x[first]
    if (any(changes)) {
      row <- which(changes)[1L]
      stop_laplace(
        "invalid_value",
        paste0(
          "`", nm, "` changes inside the level `", g[row], "` of `", grouping, "` (rows ", first[row], " and ", row,
          "), and an equation of this term takes one value for each level."
        ),
        where = paste0("equation of `", path, "`"), argument = "data"
      )
    }
  }
}
