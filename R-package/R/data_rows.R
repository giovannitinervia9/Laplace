# New rows: the columns of a fit made again from other data, with what the fit learned; and the two checks that need the
# columns of the fit: a term that reads the whole column, and a column that is a combination of others.

# ---------------------------------------------------------------- new rows

# What model_data() keeps for new rows, small whatever the number of rows:
#   variables  for each variable, its kind, its levels or the names of its columns, and its smallest, middle and largest value
#   session    the values of the session that the formulas used
#   formulas   for each formula, what makes the same columns
#   recipes    for each column of the table but the response, what it is made of
#   left_out   for each equation that has some, the columns that are combinations of others
learned_from <- function(book) {
  variables <- lapply(stats::setNames(nm = names(book$read)), function(nm) {
    x <- book$read[[nm]]
    list(
      kind = kind_of(x), levels = levels(x), names = if (length(dim(x)) == 2L) list(own_names(x)),
      with_place = if (!is.null(book$keep[[nm]])) book$levels[[nm]],
      values = if (!is.factor(x) && !is.logical(x) && length(dim(x)) != 2L) x[order(x)[c(1L, (length(x) + 1L) %/% 2L, length(x))]]
    )
  })
  list(
    variables = variables, session = book$session, formulas = book$formulas, recipes = book$recipes,
    left_out = book$left_out
  )
}

own_names <- function(x) attr(x, if (inherits(x, "Matrix")) "Dimnames" else "dimnames")[[2L]]

kind_of <- function(x) {
  if (length(dim(x)) == 2L) {
    paste("a matrix of", counted(dim(x)[2L], "column"))
  } else if (is.factor(x)) {
    "a factor or text"
  } else if (is.logical(x)) {
    "TRUE and FALSE"
  } else if (inherits(x, "Date")) {
    "a date"
  } else if (inherits(x, "POSIXct")) {
    "a time"
  } else if (inherits(x, "difftime")) {
    "a difference of times"
  } else {
    "numbers"
  }
}

# The columns of the table for new rows, all or those in `columns`, with the names that they have in the fit. A level that
# a grouping does not have in the fit comes after the others. `undetermined` has, for each equation in which something was
# left out, TRUE where its value depends on that.
new_rows <- function(learned, data, where, columns = names(learned$recipes)) {
  tryCatch(
    make_new_rows(learned, data, where, columns),
    laplace_error = function(e) {
      fields <- lapply(e[c("sentence", "remedy")], function(x) if (!is.null(x)) gsub("`data`", "`newdata`", x, fixed = TRUE))
      stop_laplace(e$code, fields$sentence, fields$remedy, e$where, if (identical(e$argument, "data")) "newdata" else e$argument)
    }
  )
}

make_new_rows <- function(learned, data, where, columns) {
  book <- new_book(data, where)
  book$session <- learned$session
  recipes <- learned$recipes[columns]
  used <- unique(c(unlist(lapply(recipes, function(r) r$formula)), vapply(learned$left_out, function(l) l$formula, "")))
  formulas <- learned$formulas[used]
  in_formulas <- setdiff(unique(unlist(lapply(formulas, function(f) all.vars(f$formula)))), names(learned$session))
  for (nm in unique(c(in_formulas, unlist(lapply(recipes, function(r) r$variables))))) {
    read_column(nm, book, where, emptyenv(), in_formula = FALSE)
    book$read[[nm]] <- like_the_fit(book$read[[nm]], nm, learned$variables[[nm]], nm %in% in_formulas, where)
  }
  check_missing(book)
  if (is.na(book$rows)) {
    book$rows <- if (length(data) > 0L) NROW(data[[1L]]) else 0L
  }
  made <- lapply(formulas, function(f) formula_columns(f$formula, f$where, NULL, book, sparse = TRUE, learned = f))
  list(
    rows = book$rows,
    columns = lapply(recipes, function(r) {
      if (!is.null(r$constant)) {
        rep(r$constant, book$rows)
      } else if (isTRUE(r$row_number)) {
        as.double(seq_len(book$rows))
      } else if (!is.null(r$formula)) {
        x <- made[[r$formula]]$values[[r$label]]
        if (is.null(r$columns)) x else if (r$single) as.vector(x[, r$columns]) else x[, r$columns, drop = FALSE]
      } else if (is.null(r$levels)) {
        as_numbers(book$read[[r$variables]])
      } else {
        x <- grouping_of(r$variables, book, where)
        new <- setdiff(levels(droplevels(x)), r$levels)
        if (r$closed && length(new) > 0L) {
          refuse_level(x, paste(r$variables, collapse = ":"), new, r$levels, where)
        }
        factor(x, levels = c(r$levels, new))
      }
    }),
    undetermined = lapply(learned$left_out, function(l) reads_left_out(made[[l$formula]], l, book$rows))
  )
}

# A variable of new rows must be what it was in the fit. A factor has the levels of the fit first, so that a function that
# reads their numbers, such as `as.integer(sex)`, gives the same.
like_the_fit <- function(x, name, was, in_formula, where) {
  refuse <- function(...) stop_laplace("invalid_value", paste0("`", name, "` ", ...), where = where, argument = "data")
  if (kind_of(x) != was$kind) {
    refuse("is ", kind_of(x), ", and was ", was$kind, " in the data of the fit.")
  }
  own <- if (length(dim(x)) == 2L) own_names(x)
  if (!is.null(own) && !is.null(was$names[[1L]]) && !identical(own, was$names[[1L]])) {
    refuse("has the columns ", quoted(own), ", and had ", quoted(was$names[[1L]]), " in the data of the fit.")
  }
  if (!is.factor(x)) {
    return(x)
  }
  known <- union(was$levels, was$with_place)
  new <- setdiff(levels(x), known)
  if (in_formula && length(new) > 0L) {
    refuse_level(x, name, new, known, where)
  }
  factor(x, levels = c(known, new))
}

refuse_level <- function(x, name, new, known, where) {
  row <- match(new[1L], x)
  stop_laplace(
    "unknown_name",
    paste0(
      "`", name, "` has the level `", new[1L], "` (row ", row, "), which is not in the data of the fit. Its levels are ",
      quoted(known), "."
    ),
    where = where, argument = "data"
  )
}

# ---------------------------------------------------------------- terms that read the whole column

# A function that reads the whole column, such as `x / max(x)`, gives other values on new rows, in silence. It is found by
# making some rows again, each alone, as new rows are made: five along the data, and those with the lowest and the highest
# value, or with each of the first levels, of what the function gives.
check_rows_alone <- function(terms, frame, book, where) {
  at <- which(!(names(frame) %in% names(book$read)))
  expressions <- as.list(attr(terms, "predvars"))[-1L]
  for (k in at) {
    full <- frame[[k]]
    text <- is.factor(full) || is.character(full) || is.logical(full)
    ends <- if (text) {
      utils::head(which(!duplicated(full)), 10L)
    } else {
      apply(as.matrix(full), 2L, function(v) c(which.min(v), which.max(v)))
    }
    rows <- utils::head(unique(c(round(seq(1, book$rows, length.out = 5L)), ends)), 50L)
    read <- book$read[intersect(all.vars(expressions[[k]]), names(book$read))]
    size <- if (!text) max(abs(full))
    if (!text && !is.finite(size)) {
      next  # refused later, with its rows
    }
    same <- vapply(rows, function(i) {
      row <- lapply(read, function(x) if (length(dim(x)) == 2L) x[i, , drop = FALSE] else x[i])
      one <- tryCatch(
        suppressWarnings(eval(expressions[[k]], c(row, book$session), environment(terms))),
        error = function(e) NULL
      )
      then <- if (is.matrix(full)) full[i, ] else full[i]
      length(one) == length(then) && if (text) {
        identical(as.character(one), as.character(then))
      } else {
        isTRUE(all(abs(as.numeric(one) - as.numeric(then)) <= 1e-8 * size))
      }
    }, logical(1))
    if (!all(same)) {
      stop_laplace(
        "invalid_value",
        paste0("`", names(frame)[k], "` reads the whole column, and would give other values on new rows."),
        "Compute it in the data first, as a column of its own.", where, "formula"
      )
    }
  }
}

# ---------------------------------------------------------------- columns that are combinations of others

# The triangular matrix R of the QR decomposition of many rows, made from those of blocks of rows: it needs the memory of
# one block, and the rank of some columns of the data is the rank of those columns of R. `block(rows)` gives the columns.
triangle_of <- function(block, n, size = 20000L) {
  parts <- lapply(seq(1L, n, by = size), function(first) qr.R(qr(block(first:min(n, first + size - 1L)), tol = 0)))
  if (length(parts) == 1L) parts[[1L]] else qr.R(qr(do.call(rbind, parts), tol = 0))
}

rank_of <- function(x) if (ncol(x) == 0L) 0L else qr(x, tol = 1e-7)$rank

# Compares the linear columns of an equation, in the order of the formula, the constant first: as in lm(), a column that is
# a combination of those before it is left out. The coefficients in `known` are not compared: they are held, or another
# equation determines them. It gives the names left out, the matrix by which the others make them, and their size.
compare_columns <- function(made, curves, known, book, where) {
  names <- setdiff(unlist(made$names, use.names = FALSE), known)
  if (length(setdiff(names, "(Intercept)")) == 0L) {
    return(NULL)
  }
  linear <- block_of(made, names)
  constant <- function(rows) matrix(1, length(rows), 1L)
  blocks <- c(list(linear, constant), lapply(curves, function(f) f$near), lapply(curves, function(f) f$free))
  widths <- vapply(blocks, function(f) ncol(f(1L)), 1L)
  # a row of weight 0 says nothing about the coefficients
  used <- if (is.null(book$used)) seq_len(book$rows) else book$used
  r <- triangle_of(function(rows) do.call(cbind, lapply(blocks, function(f) f(used[rows]))), length(used))
  of <- rep(seq_along(blocks), widths)

  q <- qr(r[, of == 1L, drop = FALSE], tol = 1e-7)
  kept <- q$pivot[seq_len(q$rank)]
  out <- q$pivot[-seq_len(q$rank)]
  for (k in seq_along(curves)) {
    base <- r[, of %in% c(1L, 2L, 2L + k), drop = FALSE]
    near <- r[, of %in% c(2L, 2L + k), drop = FALSE]
    free <- r[, of == 2L + length(curves) + k, drop = FALSE]
    if (shares_free(base, near, free)) {
      refuse_free_curve(curves[[k]], base, free, made$names, names, where)
    }
  }
  if (length(out) == 0L) {
    return(NULL)
  }
  top <- qr.R(q)
  first <- seq_len(q$rank)
  by <- backsolve(top[first, first, drop = FALSE], top[first, -first, drop = FALSE])
  order <- order(out)
  size <- sqrt(colSums(r[, out[order], drop = FALSE]^2) / length(used))
  list(out = names[out][order], kept = names[kept], by = by[, order, drop = FALSE], size = size)
}

# A function that gives the columns `names` of some rows, as a matrix.
block_of <- function(made, names) {
  parts <- lapply(names(made$names), function(label) {
    keep <- made$names[[label]] %in% names
    x <- made$values[[label]]
    if (!any(keep)) {
      NULL
    } else if (is.null(x)) {
      function(rows) matrix(1, length(rows), 1L)
    } else if (is.null(dim(x))) {
      function(rows) matrix(as.double(x[rows]), ncol = 1L)
    } else {
      function(rows) x[rows, keep, drop = FALSE]
    }
  })
  parts <- Filter(Negate(is.null), parts)
  function(rows) do.call(cbind, lapply(parts, function(f) f(rows)))
}

left_out_note <- function(path, names) {
  paste0(
    quoted(paste0(path, ":", names)),
    if (length(names) == 1L) {
      " is left out: its column is a linear combination of the columns before it."
    } else {
      " are left out: their columns are combinations of those before them."
    }
  )
}

# The rows in which what was left out is not the combination that it is in the fit.
reads_left_out <- function(made, left, n) {
  at <- seq_len(n)
  out <- block_of(made, left$out)(at)
  kept <- if (length(left$kept) > 0L) block_of(made, left$kept)(at) else matrix(0, n, 0L)
  # the rounding of `by` is measured by the size of the column in the fit: a new value can be 0
  scale <- abs(out) + abs(kept) %*% abs(left$by) + rep(left$size, each = n)
  unname(rowSums(abs(out - kept %*% left$by) > 1e-7 * scale) > 0)
}

# The functions that a term of an equation has without a penalty, besides the constants: the powers of the variable of a
# smooth below the order of its penalty, for each level or times the numbers of `by`. `near` are the columns that go with them, the constant of each level or the numbers of `by`.
# The library compares two terms by the names of their columns, and does not see `age` in `I(2 * age)`.
free_curves <- function(eq, path, book) {
  nothing <- function(rows) matrix(0, length(rows), 0L)
  standard <- function(nm) {
    x <- as.double(unclass(book$read[[nm]]))
    s <- stats::sd(x)
    (x - mean(x)) / if (is.na(s) || s == 0) 1 else s
  }
  Filter(Negate(is.null), lapply(eq@terms, function(tm) {
    v <- tm@values
    name <- paste0(path, ":", tm@label)
    if (!(tm@kind %in% c("s", "te")) || length(v$references) > 0L) {
      return(NULL)
    }
    powers <- lapply(v$smooths, function(s) {
      periodic <- s@name %in% c("cyclic_smooth", "fourier_smooth")
      0:(if (periodic) 0 else if (s@name == "pspline_smooth") s@values$diff - 1 else s@values$order - 1)
    })
    powers <- as.matrix(expand.grid(powers))[-1L, , drop = FALSE]
    by <- if (!is.null(v$by)) book$read[[v$by]]
    if (is.logical(by)) by <- factor(by)
    # ponytail: a curve for each of many levels would make a matrix of thousands of columns, and is not compared
    if (nrow(powers) == 0L || nlevels(by) > 50L) {
      return(NULL)
    }
    x <- lapply(v$variables, standard)
    curves <- function(rows) {
      apply(powers, 1L, function(p) Reduce(`*`, Map(function(z, k) z[rows]^k, x, p)), simplify = FALSE)
    }
    near <- if (is.null(by)) {
      nothing
    } else if (is.factor(by)) {
      function(rows) outer(as.integer(by)[rows], seq_len(nlevels(by)), `==`) + 0
    } else {
      function(rows) matrix(as.double(by[rows]), ncol = 1L)
    }
    list(name = name, near = near, free = function(rows) {
      each <- near(rows)
      do.call(cbind, lapply(curves(rows), function(f) if (is.null(by)) f else f * each))
    })
  }))
}

# TRUE when the linear columns have, besides what is `near`, something of the curve: they add less beside it than alone.
shares_free <- function(base, near, free) {
  rank_of(cbind(base, free)) - rank_of(cbind(near, free)) < rank_of(base) - rank_of(near)
}

# Says which columns of the formula are in the curve: those that are by themselves, or those that together are.
refuse_free_curve <- function(curve, base, free, made_names, names, where) {
  labels <- setdiff(names(made_names), "(Intercept)")
  near <- base[, -seq_along(names), drop = FALSE]
  shares <- function(labels) {
    shares_free(cbind(base[, which(names %in% unlist(made_names[labels])), drop = FALSE], near), near, free)
  }
  alone <- vapply(labels, shares, logical(1))
  columns <- if (any(alone)) labels[alone] else labels
  for (label in if (!any(alone)) rev(labels)) {
    if (shares(setdiff(columns, label))) columns <- setdiff(columns, label)
  }
  one <- length(columns) == 1L
  is_smooth <- !grepl(":(seg|jseg)\\(", curve$name)
  stop_laplace(
    "not_identified",
    paste0(
      quoted(columns), if (one) " is" else " are", " already in `", curve$name, "`, ",
      if (is_smooth) "whose penalty does not act on the polynomials below its order." else "which has a straight line without a penalty."
    ),
    paste0(
      "Take ", if (one) "it" else "them", " out of the formula, or ",
      if (is_smooth) "lower the `order` (or `diff`) of the smoother." else "write `linear = FALSE` in the term."
    ),
    where, "formula"
  )
}
