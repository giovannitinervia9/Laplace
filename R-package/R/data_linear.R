# The columns that a formula of variables makes. They are those of model.matrix(), with two differences: the coding of a
# factor is the one of the model and never the one of options("contrasts"), and a variable of numbers that stands alone
# is passed by its name, so that the library knows it beside `s(x)`. It gives
#   names     for each column of the formula, `(Intercept)` too, the names of its coefficients
#   values    for each but the intercept: numbers, or a matrix with the names of its columns
#   places    the levels of a factor that is the whole formula
# and keeps in the book what makes the same columns for new rows; with `learned`, what was kept, it makes them.
# `sparse`: a sparse matrix may stand in it. `places`: the name of a term whose law reads the place of each level, so
# that those without rows stay.
formula_columns <- function(f, where, contrasts, book, sparse = FALSE, places = NULL, learned = NULL) {
  terms <- stats::terms(f)
  labels <- attr(terms, "term.labels")
  alone <- lapply(stats::setNames(nm = labels), function(label) {
    e <- str2lang(label)
    if (is.symbol(e)) book$read[[as.character(e)]]
  })
  of_sparse <- vapply(alone, inherits, logical(1), what = "Matrix")
  for (nm in all.vars(f)) {
    inside <- nm %in% unlist(lapply(labels[!of_sparse], function(label) all.vars(str2lang(label))))
    if (inherits(book$read[[nm]], "Matrix") && (inside || !sparse)) {
      stop_laplace(
        "invalid_value", paste0("`", nm, "` is a sparse matrix, which can be used only as the whole `x` of a penalized term."),
        where = where, argument = "data"
      )
    }
  }
  numbers <- vapply(alone, function(x) !is.null(x) && !is.factor(x) && !is.logical(x), logical(1))
  made <- if (!all(numbers)) {
    if (!is.null(learned)) {
      terms <- learned$terms
    } else if (any(of_sparse)) {
      terms <- stats::drop.terms(terms, which(of_sparse))
    }
    coded_columns(terms, where, contrasts, book, places, learned)
  }
  out <- list(names = if (attr(terms, "intercept") == 1L) list("(Intercept)" = "(Intercept)") else list(), values = list())
  for (label in labels) {
    x <- alone[[label]]
    if (numbers[[label]] && is.null(dim(x))) {
      x <- as_numbers(x)
      nms <- label
    } else if (of_sparse[[label]] || is.null(made)) {
      # ponytail: names on a dense matrix of the user copy it; pass them apart if the memory of a large one matters
      nms <- if (is.null(learned)) column_names_of(x, label) else learned$names[[label]]
      if (of_sparse[[label]]) methods::slot(x, "Dimnames") <- list(NULL, nms) else dimnames(x) <- list(NULL, nms)
    } else {
      x <- made$matrix[, made$of == match(label, made$labels), drop = FALSE]
      nms <- colnames(x)
      if (!is.null(learned) && !identical(nms, learned$names[[label]])) {
        stop_laplace(
          "invalid_value", paste0("`", label, "` gives different columns on `newdata` than on the data of the fit."), where = where, argument = "data"
        )
      }
      dimnames(x) <- list(NULL, nms)
    }
    check_finite(x, label, where)
    out$names[[label]] <- nms
    out$values[[label]] <- x
  }
  twice <- anyDuplicated(unlist(out$names))
  if (twice > 0L) {
    stop_laplace(
      "conflict", paste0("two coefficients would be called `", unlist(out$names)[twice], "`."),
      "Rename one of the variables.", where, "data"
    )
  }
  if (is.null(learned)) {
    book$formulas[[where]] <- c(list(formula = f, where = where, names = out$names), made[c("terms", "levels", "codings")])
  }
  c(out, made["places"])
}

# The names that model.matrix() gives to the columns of a matrix.
column_names_of <- function(x, label) {
  own <- attr(x, if (inherits(x, "Matrix")) "Dimnames" else "dimnames")[[2L]]
  if (is.null(own)) own <- if (dim(x)[2L] == 1L) "" else seq_len(dim(x)[2L])
  paste0(label, own)
}

coded_columns <- function(terms, where, contrasts, book, places, learned) {
  frame <- tryCatch(
    stats::model.frame(
      terms, data = c(Filter(function(x) !inherits(x, "Matrix"), book$read), book$session), na.action = stats::na.pass
    ),
    laplace_error = stop,
    error = function(e) {
      stop_laplace("invalid_value", paste0("its columns cannot be made: ", conditionMessage(e)), where = where)
    }
  )
  if (nrow(frame) != book$rows) {
    # only values of the session: `mu ~ 1 + k`
    stop_laplace(
      "unknown_name", paste0(quoted(names(frame)), " must be made of columns of `data`."), where = where, argument = "data"
    )
  }
  if (is.null(learned)) {
    check_rows_alone(attr(frame, "terms"), frame, book, where)
  }
  codings <- list()
  for (nm in names(frame)) {
    v <- frame[[nm]]
    if (is.logical(v)) {
      v <- factor(v, levels = c(FALSE, TRUE))
    } else if (is.character(v)) {
      v <- factor(v, levels = sort(unique(v), method = "radix"))
    }
    if (anyNA(v)) {
      rows <- rows_with(is.na, v)
      stop_laplace(
        "invalid_value",
        paste0("`", nm, "` has no value in ", if (length(rows) == 1L) "row " else "rows ", rows_text(rows), "."),
        where = where, argument = "data"
      )
    }
    check_finite(v, nm, where)
    if (is.factor(v) && !is.null(learned)) {
      known <- learned$levels[[nm]]
      new <- setdiff(unique(as.character(v)), known)
      if (length(new) > 0L) refuse_level(v, nm, new, known, where)
      frame[[nm]] <- factor(v, levels = known)
      codings[[nm]] <- learned$codings[[nm]]
    } else if (is.factor(v)) {
      if (is.null(places)) {
        v <- without_empty_levels(v, nm, book)
      } else if (!is.null(book$levels[[nm]])) {
        v <- factor(v, levels = book$levels[[nm]])
        book$keep[[nm]] <- c(book$keep[[nm]], places)
      }
      codings[[nm]] <- coding_of(v, nm, contrasts[[nm]], where)
      frame[[nm]] <- v
    }
  }
  book$factors <- union(book$factors, names(codings))

  # ponytail: a variable that stands alone is also a column of this matrix; make it without them if memory matters
  terms <- attr(frame, "terms")
  x <- stats::model.matrix(terms, frame, contrasts.arg = if (length(codings) > 0L) codings)
  list(
    matrix = x, of = attr(x, "assign"), labels = attr(terms, "term.labels"), terms = terms,
    places = if (length(frame) == 1L) levels(frame[[1L]]),
    levels = lapply(frame[names(codings)], levels), codings = codings
  )
}

# Puts in the table what formula_columns() made, without the columns `left_out`, and gives the name there of each column of
# the formula: NA for one that is left out whole.
add_made <- function(made, book, where, left_out = character(0)) {
  out <- character(0)
  for (label in names(made$values)) {
    x <- made$values[[label]]
    keep <- !(made$names[[label]] %in% left_out)
    recipe <- if (is.null(dim(x))) {
      list(variables = as.character(str2lang(label)))
    } else {
      list(formula = where, label = label, single = FALSE)
    }
    if (!all(keep) && any(keep)) {
      x <- x[, keep, drop = FALSE]
      recipe$columns <- which(keep)
    }
    out[[label]] <- if (any(keep)) {
      add_column(book, if (is.null(dim(x))) as.character(str2lang(label)) else label, x, recipe)
    } else {
      NA_character_
    }
  }
  out
}

linear_data <- function(eq, path, contrasts, book) {
  # equations with the same formula have the same columns, and are compared once
  formula <- paste(c(deparse(eq@linear), format(environment(eq@linear))), collapse = " ")
  same <- book$linear[[formula]]
  where <- if (is.null(same)) paste0("equation of `", path, "`") else same$where
  made <- if (is.null(same)) formula_columns(eq@linear, where, contrasts, book) else same$made
  own <- unlist(made$names, use.names = FALSE)
  first <- book$first_linear[startsWith(book$first_linear, paste0(path, ":"))]
  known <- c(names(eq@held), names(eq@equal), substring(first, nchar(path) + 2L))
  known <- own[without_spaces(own) %in% without_spaces(known)]
  curves <- free_curves(eq, path, book)
  plain <- length(known) == 0L && length(curves) == 0L
  left <- if (plain && isTRUE(same$compared)) same$left else compare_columns(made, curves, known, book, paste0("equation of `", path, "`"))
  if (is.null(same) || plain) {
    book$linear[[formula]] <- list(where = where, made = made, compared = plain, left = left)
  }
  if (!is.null(left)) {
    book$left_out[[path]] <- c(list(formula = where), left)
    book$notes <- c(book$notes, left_out_note(path, left$out))
  }
  list(names = made$names, columns = add_made(made, book, where, left$out), left_out = as.character(left$out))
}

# The matrix that codes a factor: a row for each level, and a column less than the levels.
coding_of <- function(x, name, given, where) {
  refuse <- function(...) stop_laplace("invalid_value", paste0("`contrasts`: ", ...), where = where, argument = "contrasts")
  n <- nlevels(x)
  if (n < 2L) {
    stop_laplace(
      "invalid_value", paste0("`", name, "` has one level only, and there is nothing to compare."),
      "Take it out of the formula.", where, "data"
    )
  }
  if (is.null(given)) {
    given <- stats::contr.treatment
  }
  if (is.character(given) && length(given) == 1L) {
    named <- get0(given, mode = "function")
    if (is.null(named)) {
      refuse("there is no function `", given, "()` for `", name, "`.")
    }
    given <- named
  }
  if (is.function(given)) {
    # with the levels, and not with their number, the columns have the names of the levels
    given <- tryCatch(given(levels(x)), error = function(e) given(n))
  }
  if (!is.matrix(given) || !is.numeric(given)) {
    refuse("the contrast of `", name, "` must be a function such as `contr.sum`, or a matrix.")
  }
  if (nrow(given) != n) {
    refuse("that of `", name, "` has ", nrow(given), " rows and `", name, "` has ", n, " levels.")
  }
  if (ncol(given) != n - 1L || qr(cbind(1, given))$rank != n) {
    refuse("that of `", name, "` must have ", n - 1L, " independent columns, for ", n, " levels.")
  }
  if (!is.null(rownames(given)) && !identical(rownames(given), as.character(seq_len(n)))) {
    if (!setequal(rownames(given), levels(x))) {
      refuse("the rows of that of `", name, "` are not its levels, ", quoted(levels(x)), ".")
    }
    given <- given[levels(x), , drop = FALSE]
  }
  given
}

# The names in `shared` and `fixed` that carry a level can be checked only now, and must be one coefficient each.
check_names_with_data <- function(equations, linear, where) {
  first <- unique(unlist(lapply(equations, function(eq) unlist(eq@equal))))
  owner <- vapply(first, function(nm) {
    own <- names(equations)[startsWith(nm, paste0(names(equations), ":"))]
    own[which.max(nchar(own))]
  }, character(1))
  for (path in names(equations)) {
    eq <- equations[[path]]
    named <- list(
      fixed = names(eq@held),
      shared = c(names(eq@equal), substring(first[owner == path], nchar(path) + 2L))
    )
    made <- linear[[path]]$names
    for (argument in names(named)) {
      for (nm in named[[argument]]) {
        if (without_spaces(nm) %in% without_spaces(unlist(made))) {
          next
        }
        if (nm %in% names(made)) {
          stop_laplace(
            "invalid_value",
            paste0("`", argument, "`: `", path, ":", nm, "` is more than one coefficient."),
            paste0("Its coefficients are ", quoted(paste0(path, ":", made[[nm]])), "."), where, argument
          )
        }
        stop_laplace(
          "unknown_name", paste0("`", argument, "`: there is no `", path, ":", nm, "` in the model."),
          paste0("The names are ", quoted(paste0(path, ":", unlist(made))), "."), where, argument
        )
      }
    }
  }
}
