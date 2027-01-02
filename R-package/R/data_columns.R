# The data that a model reads: a table of columns for the library, made from a data frame or a named list.
# model_data() gives
#   rows      the number of rows
#   columns   by the name that the library gets: numbers, a factor, or a matrix, dense or sparse, with the names of its
#             columns
#   matrices  the matrices of known_matrix(), by the name of their term or block
#   model     the model with the names of these columns and of the hyperparameters that depend on them
#   linear    for each equation, by its name: `names`, the coefficients of each column of the formula; `columns`, the
#             name in the table of each column;
#             `left_out` has the coefficients whose column is a combination of others, and is not in the table
#   weights, by  the names in the table of two columns that are not of the model: the weights of the rows, and the factor
#             whose levels a cross-validation keeps together
#   learned   what makes the same columns for new rows, see new_rows()
#   variables the variables of the model as they were given, for the plots
#   notes     lines for the user on what was done to the data
model_data <- function(m, data, where, weights = NULL, by = NULL) {
  book <- new_book(data, where)
  reads <- model_reads(m)
  for (r in reads) {
    read_column(r$name, book, r$where, r$env, r$kind == "variable")
  }
  if (!is.null(weights)) read_column(weights, book, "`weights`", emptyenv(), in_formula = FALSE)
  if (!is.null(by)) read_column(by, book, "`sparse_criterion`", emptyenv(), in_formula = FALSE)
  check_missing(book)
  # numbers have their own name in the table, also when the same variable is a factor elsewhere
  read_response_data(m, response_roles(m@response), book)
  for (kind in c("numbers", "factor")) {
    for (r in reads) {
      if (r$kind == kind && kind == "numbers") add_numbers(r$name, book, r$where)
      if (r$kind == "by" && kind == "factor" && is.factor(book$read[[r$name]])) add_factor(r$name, book, r$where)
    }
  }
  if (!is.null(weights)) weights <- add_weights(weights, book)
  if (!is.null(by)) by <- add_factor(by, book, "`sparse_criterion`")

  first <- names_shared_with(m)
  book$first <- first$hyper
  book$first_linear <- first$linear
  linear <- list()
  equations <- list()
  m@distrib <- distrib_with_data(m@distrib, book)
  weights_by <- if (m@distrib@name == "mixture") column_text(m@distrib@values$by)
  m <- walk_model(
    m,
    on_equation = function(eq, paths) {
      path <- paths[1L]
      made <- linear_data(eq, path, m@contrasts, book)
      linear[[path]] <<- made
      equations[[path]] <<- eq
      eq@data_columns <- made$columns
      own <- unlist(made$names, use.names = FALSE)
      at <- match(without_spaces(names(eq@held)), without_spaces(own))
      names(eq@held) <- ifelse(is.na(at), names(eq@held), own[at])
      by <- if (identical(m@parameters[[path]]$base, "weight")) weights_by else book$within[[path]]
      if (!is.null(by)) check_within(path, made$columns, by, book)
      eq
    },
    on_term = function(tm, paths) term_with_data(tm, paths[1L], m@contrasts, book),
    on_block = function(b, paths) block_with_data(b, book)
  )
  for (nm in setdiff(names(m@contrasts), book$factors)) {
    near <- did_you_mean(nm, book$factors)
    stop_laplace(
      "unknown_name", paste0("`contrasts`: `", nm, "` is not a factor of the formulas."),
      if (!is.null(near)) paste0("Did you mean `", near, "`?"), where, "contrasts"
    )
  }
  check_names_with_data(equations, linear, where)
  list(
    rows = book$rows, columns = book$columns, matrices = book$matrices, model = m, linear = linear,
    weights = weights, by = by, learned = learned_from(book), variables = book$read,
    notes = unique(c(level_notes(book), book$notes))
  )
}

new_book <- function(data, where) {
  book <- new.env(parent = emptyenv())
  book$where <- where
  book$given <- data
  book$rows <- check_data_table(data, where)
  for (field in c("read", "session", "columns", "recipes", "formulas", "left_out", "linear", "groupings", "matrices")) {
    book[[field]] <- list()
  }
  book$notes <- character(0)
  book$factors <- character(0)
  book$levels <- list()  # all the levels of the factors that have some without rows, and who keeps them
  book$keep <- list()
  book
}

# The names in the model that other quantities are equal to: hyperparameters, and coefficients of linear parts.
names_shared_with <- function(m) {
  out <- linear <- character(0)
  walk_model(
    m,
    on_equation = function(eq, paths) {
      linear <<- c(linear, unlist(eq@equal))
      eq
    },
    on_term = function(tm, paths) {
      out <<- c(out, unlist(tm@values$equal))
      tm
    },
    on_block = function(b, paths) {
      out <<- c(out, unlist(b$equal))
      b
    }
  )
  list(hyper = unique(out), linear = unique(linear))
}

# The number of rows of `data`; NA for a list, whose first column gives it.
check_data_table <- function(data, where) {
  refuse <- function(sentence) stop_laplace("invalid_value", sentence, where = where, argument = "data")
  if (!is.list(data) || (!is.data.frame(data) && !is.null(oldClass(data)))) {
    refuse(paste0("`data` must be a data frame or a named list of columns, not ", class(data)[1L], "."))
  }
  if (length(data) > 0L && (is.null(names(data)) || anyNA(names(data)) || !all(nzchar(names(data))))) {
    refuse("every column of `data` needs a name.")
  }
  if (anyDuplicated(names(data))) {
    refuse(paste0("`data` has two columns called `", names(data)[anyDuplicated(names(data))], "`."))
  }
  if (is.data.frame(data) && nrow(data) == 0L) {
    refuse("`data` has no rows.")
  }
  if (is.data.frame(data)) nrow(data) else NA_integer_
}

# Reads a variable of a formula once, and keeps it in `book$read`. One that `data` does not have may be an option of a
# function, such as the `k` of `poly(x, k)`: a value of the session that cannot be taken for a column.
read_column <- function(name, book, where, env, in_formula = TRUE) {
  if (name %in% names(book$read)) {
    return(invisible(NULL))
  }
  if (!(name %in% names(book$given))) {
    value <- get0(name, envir = env, inherits = TRUE)
    if (in_formula && is.atomic(value) && !is.null(value) && (NROW(value) != book$rows || book$rows == 1L)) {
      book$session[[name]] <- value
      return(invisible(NULL))
    }
    near <- did_you_mean(name, names(book$given))
    remedy <- if (is.list(value)) {
      "Write a column by its name alone, without `$`."
    } else if (is.atomic(value) && !is.null(value)) {
      "A variable with that name exists outside `data`: add it to `data`."
    } else if (!is.null(near)) {
      paste0("Did you mean `", near, "`?")
    }
    stop_laplace("unknown_name", paste0("`", name, "` is not in `data`."), remedy, where, "data")
  }
  x <- prepare_column(book$given[[name]], name, book)
  if (is.na(book$rows)) {
    book$rows <- NROW(x)
    if (book$rows == 0L) {
      stop_laplace("invalid_value", "`data` has no rows.", where = book$where, argument = "data")
    }
  }
  if (NROW(x) != book$rows) {
    stop_laplace(
      "invalid_value",
      paste0("`", name, "` has ", NROW(x), " rows and `", names(book$read)[1L], "` has ", book$rows, "."),
      where = book$where, argument = "data"
    )
  }
  book$read[[name]] <- x
}

# A column in one of the forms that are read: numbers, TRUE and FALSE, a date or a time, a factor, a matrix of numbers.
prepare_column <- function(x, name, book) {
  refuse <- function(text, remedy = NULL) {
    stop_laplace("invalid_value", paste0("`", name, "` is ", text, "."), remedy, book$where, "data")
  }
  if (inherits(x, "Matrix")) {
    if (!requireNamespace("Matrix", quietly = TRUE)) {
      refuse("a matrix of the package `Matrix`, which is not installed")
    }
    if (!inherits(x, "dgCMatrix")) {
      x <- methods::as(methods::as(methods::as(x, "dMatrix"), "generalMatrix"), "CsparseMatrix")
    }
    return(x)
  }
  if (length(dim(x)) == 1L) {
    x <- as.vector(x)
  }
  if (inherits(x, "AsIs")) {
    class(x) <- setdiff(oldClass(x), "AsIs")
  }
  if (is.character(x) && is.null(dim(x))) {
    x <- factor(x, levels = sort(unique(as.vector(x)), method = "radix"))
  }
  if (is.factor(x)) {
    return(without_empty_levels(x, name, book))
  }
  if (inherits(x, "difftime")) {
    units(x) <- "days"
    return(x)
  }
  if (inherits(x, "POSIXlt")) {
    refuse("of class POSIXlt, which is not read", paste0("Write `as.POSIXct(", name, ")` in the data."))
  }
  plain <- is.null(oldClass(x)) || inherits(x, c("Date", "POSIXct", "ts"))
  if (!plain || !(is.double(x) || is.integer(x) || is.logical(x))) {
    refuse(paste0("of class ", class(x)[1L], ", which is not read"))
  }
  if (is.matrix(x) && is.logical(x)) {
    storage.mode(x) <- "integer"
  }
  x
}

without_empty_levels <- function(x, name, book) {
  if (all(tabulate(x, nlevels(x)) > 0L)) {
    return(x)
  }
  book$levels[[name]] <- levels(x)
  droplevels(x)
}

level_notes <- function(book) {
  vapply(names(book$levels), function(nm) {
    x <- book$given[[nm]]
    with_rows <- if (is.null(x)) book$left[[nm]] else unique(as.character(x))
    empty <- setdiff(book$levels[[nm]], with_rows)
    one <- length(empty) == 1L
    kept <- unique(book$keep[[nm]])
    paste0(
      "`", nm, "`: ", if (one) "level " else "levels ", quoted(empty), if (one) " has" else " have", " no rows",
      if (length(kept) == 0L) {
        if (one) " and is left out." else " and are left out."
      } else {
        paste0(if (one) ", and keeps its place in " else ", and keep their place in ", quoted(kept), ".")
      }
    )
  }, "", USE.NAMES = FALSE)
}

# The first rows in `which`, as text.
rows_text <- function(which) {
  paste0(paste(utils::head(which, 5L), collapse = ", "), if (length(which) > 5L) paste(" and", length(which) - 5L, "more"))
}

# The numbers of a column that can be missing or infinite: those that a sparse matrix has.
entries <- function(x) if (inherits(x, "Matrix")) attr(x, "x") else x

rows_with <- function(test, x) {
  if (inherits(x, "Matrix")) {
    return(sort(unique(attr(x, "i")[test(attr(x, "x"))])) + 1L)
  }
  bad <- test(x)
  which(if (is.matrix(bad)) rowSums(bad) > 0 else bad)
}

check_missing <- function(book) {
  found <- character(0)
  for (nm in names(book$read)) {
    if (anyNA(entries(book$read[[nm]]))) {
      rows <- rows_with(is.na, book$read[[nm]])
      found <- c(found, paste0("`", nm, "`: ", length(rows), if (length(rows) == 1L) " row (" else " rows (", rows_text(rows), ")"))
    }
  }
  if (length(found) > 0L) {
    stop_laplace(
      "missing_value", paste0("the model reads columns with missing values. ", paste(found, collapse = "; "), "."),
      "Remove these rows from `data`: missing values are not supported in this version.", book$where, "data"
    )
  }
}

# Puts the weights in the table, gives their name there, and keeps the rows that count.
add_weights <- function(name, book) {
  at <- add_numbers(name, book, "`weights`")
  w <- book$columns[[at]]
  refuse <- function(...) {
    stop_laplace("invalid_value", paste0("`", name, "` is a weight and is ", ...), where = book$where, argument = "weights")
  }
  if (any(w < 0)) {
    rows <- which(w < 0)
    refuse("negative in ", if (length(rows) == 1L) "row " else "rows ", rows_text(rows), ".")
  }
  if (all(w == 0)) {
    refuse("0 in every row.")
  }
  book$used <- which(w > 0)
  at
}

# What the library gets for a column of numbers. A whole number stays one, and nothing is copied.
as_numbers <- function(x) {
  if (is.logical(x)) {
    storage.mode(x) <- "integer"
  }
  if (is.null(attributes(x))) x else as.vector(unclass(x))
}

check_finite <- function(x, name, where) {
  if (is.numeric(entries(x)) && !all(is.finite(entries(x)))) {
    rows <- rows_with(function(v) !is.finite(v), x)
    stop_laplace(
      "invalid_value",
      paste0("`", name, "` is not a finite number in ", if (length(rows) == 1L) "row " else "rows ", rows_text(rows), "."),
      where = where, argument = "data"
    )
  }
}

# Puts a column in the table and gives its name there: `name`, unless another column has it. `recipe` is what new rows make
# it from: `variables`, with `levels` for a factor; a `formula`, with its `label` and `columns`; a `constant`; or the
# `row_number`.
add_column <- function(book, name, value, recipe = NULL) {
  free <- name
  k <- 1L
  while (!is.null(book$columns[[free]]) && !identical(book$columns[[free]], value)) {
    k <- k + 1L
    free <- paste0(name, " (", k, ")")
  }
  book$columns[[free]] <- value
  if (!is.null(recipe)) book$recipes[[free]] <- recipe
  free
}

# ---------------------------------------------------------------- the response

# The columns that a response names, by what they are: `y`, `time`, `event`, `lower`, `upper`, `entry`, `exit`.
response_roles <- function(response) {
  values <- response@values[setdiff(names(response@values), "exponent")]
  if (response@name == "columns") {
    return(do.call(c, lapply(responses_inside(response), response_roles)))
  }
  lapply(values, column_text)
}

read_response_data <- function(m, roles, book) {
  copula <- S7::S7_inherits(m@distrib, copula_class)
  # the margin of each column
  if (copula) margins <- rep(m@distrib@values$margins, lengths(lapply(responses_inside(m@response), response_roles)))
  for (i in seq_along(roles)) {
    name <- roles[[i]]
    law <- base_law(if (copula) margins[[i]] else m@distrib)
    x <- book$read[[name]]
    if (is.matrix(x)) {
      stop_laplace("invalid_value", paste0("the response `", name, "` is a matrix: name its columns one by one."),
                   where = book$where, argument = "response")
    }
    if (law@name == "ordinal") {
      check_ordered_response(x, name, m@parameters, book$where)
    } else {
      if (is.factor(x)) {
        x <- response_of_two_levels(x, name, law@name, book)
      }
      x <- as_numbers(x)
      if (!(names(roles)[i] %in% c("lower", "upper", "entry", "exit"))) {
        check_finite(x, name, book$where)
      }
    }
    add_column(book, name, x)
  }
  if (!copula && m@distrib@name == "multinomial") {
    add_column(book, "(size)", Reduce(`+`, lapply(roles, function(nm) as.double(book$columns[[nm]]))))
  }
  size <- if (!copula) base_law(m@distrib)@size
  if (is.list(size)) {
    add_numbers(column_text(size), book, "`distrib`")
  } else if (!is.null(size)) {
    add_column(book, "(size)", rep(as.double(size), book$rows), list(constant = as.double(size)))
  }
}

# As in glm(): the first level is 0 and the second 1.
response_of_two_levels <- function(x, name, law, book) {
  refuse <- function(sentence, remedy = NULL) {
    stop_laplace("invalid_value", paste0("`", name, "` ", sentence), remedy, book$where, "response")
  }
  if (law != "bernoulli") {
    refuse(paste0("is a factor, and ", law, " needs a numeric response."))
  }
  if (nlevels(x) != 2L) {
    refuse(paste0(
      "has ", nlevels(x), if (nlevels(x) == 1L) " level" else " levels", ", and the response of `bernoulli_distrib()` has two."
    ))
  }
  book$notes <- c(book$notes, paste0("`", name, "`: `", levels(x)[1L], "` counts as 0 and `", levels(x)[2L], "` as 1."))
  as.integer(x) - 1L
}

check_ordered_response <- function(x, name, parameters, where) {
  if (!is.ordered(x)) {
    stop_laplace(
      "invalid_value", paste0("`", name, "` must be an ordered factor."),
      paste0("Write `factor(", name, ", levels = c(...), ordered = TRUE)` in the data, with the levels from the lowest."),
      where, "response"
    )
  }
  n <- nlevels(x)
  if (n < 2L) {
    stop_laplace("invalid_value", paste0("`", name, "` has one level only."), where = where, argument = "response")
  }
  for (p in names(parameters)) {
    k <- unlist(parameters[[p]]$indices)
    if (length(k) == 1L && as.numeric(k) > n - 1) {
      stop_laplace(
        "invalid_value",
        paste0(
          "there is no `", p, "`: `", name, "` has ", n, " levels, and so ", n - 1,
          if (n == 2L) " comparison." else " comparisons."
        ),
        where = where, argument = "formula"
      )
    }
  }
}
