# From the names of the library to those of R. The library names a coefficient by equation, term and label, and a
# hyperparameter by equation, term, part and name. A term has its label of R as identifier; for the rest the description
# notes in its book, while it is written, how the library calls each thing.

start_names <- function(book) {
  book$equations <- character(0)  # by the path of an equation in R, its name in the library
  book$tables <- list()           # by the same path, the columns of its linear part by their names in the data
  book$holders <- list()          # by the path of a term, the equation of the library that holds it
  book$terms <- character(0)      # by equation and identifier, the path of a term
  book$effects <- list()          # by the path of a term or by the name of a block, its effects
  book$smooths <- list()          # by the path of a smooth, its variables
  book$bends <- list()            # by the path of a term with break-points, its variables
  book$hyper_names <- list()      # by the path of a term or by the name of a block, its hyperparameters
}

term_key <- function(equation, term) paste(equation, term, sep = "\r")

# The library calls `correlation` the only one of a matrix, and numbers the others: `known` are the names of all of them.
# It says `sd` also for the `scale` of a Student t. It numbers also the only one of a graph and the numbers of a Cholesky factor, `numbered`.
correlation_in_library <- function(nm, known, numbered = without_index(nm) == "covariance") {
  base <- without_index(nm)
  if (base == "scale") return(sub("scale", "sd", nm, fixed = TRUE))
  if (!(base %in% c("cor", "precision_correlation")) && !numbered) return(nm)
  known <- known[without_index(known) == base]
  in_library <- if (base == "cor") "correlation" else base
  if (length(known) > 1L || numbered) paste0(in_library, "[", match(without_spaces(nm), without_spaces(known)), "]") else in_library
}

equation_in_library <- function(path, book) if (path %in% book$read) path else book$equations[[path]]

# The equation `inside` of the term `name`: `mu.A` for the parameter `A` of a curve in `mu`.
note_part <- function(name, inside, part, book) {
  own <- paste0(book$holders[[name]], ".", part)
  k <- 1L
  unique_name <- own
  while (unique_name %in% book$equations) {
    k <- k + 1L
    unique_name <- paste0(own, " (", k, ")")
  }
  book$equations[[paste0(name, ":", inside)]] <- unique_name
}

# `coordinates` are the names of the effects in the library and `paths` in R.
note_effects <- function(owner, coordinates, paths, grouping, book) {
  known <- book$effects[[owner]]
  book$effects[[owner]] <- list(
    grouping = grouping, coordinates = c(known$coordinates, coordinates), paths = c(known$paths, paths)
  )
}

note_hyper <- function(v, owner, block, rename, book) {
  nms <- unique(c(names(v$params), names(v$hyper), names(v$path)))
  if (length(nms) > 0L) {
    in_library <- vapply(nms, function(nm) if (nm == "precision") "sd" else rename(nm), "")
    # an equation of a hyperparameter is told by its coefficients
    is_equation <- nms %in% names(v$subformulas)
    known <- data.frame(
      library = without_spaces(in_library), path = paste0(owner, ":", nms), equation = is_equation,
      precision = nms == "precision", link = vapply(nms, function(nm) if (nm %in% names(v$params)) paste0(v$params[[nm]], "") else "", ""), row.names = NULL
    )
    book$hyper_names[[block]] <- unique(rbind(book$hyper_names[[block]], known))
  }
}

no_name <- function(...) {
  stop_laplace("internal_error", paste0("the package has no name for ", ..., " of the library. Please report it."))
}

# The paths of the coefficients of a table with the columns `equation`, `term` and `label`.
coefficient_paths <- function(table, book) {
  out <- character(nrow(table))
  for (rows in split(seq_len(nrow(table)), term_key(table$equation, table$term))) {
    out[rows] <- paths_of_term(table$equation[rows[1L]], table$term[rows[1L]], table$label[rows], book)
  }
  if (anyNA(out)) {
    i <- which(is.na(out))[1L]
    no_name("the coefficient `", table$label[i], "`, term `", table$term[i], "`, equation `", table$equation[i], "`,")
  }
  out
}

paths_of_term <- function(equation, term, label, book) {
  # a coefficient in several places has the name of the first
  shared <- if (nzchar(equation)) equation else term
  if (shared %in% names(book$columns)) {
    return(rep(shared, length(label)))
  }
  if (!nzchar(equation)) {
    return(paths_of_effects(label, book$effects[[term]], in_block = TRUE))
  }
  own <- book$terms[term_key(equation, term)]
  if (!is.na(own)) {
    if (!is.null(book$effects[[own]])) {
      return(paths_of_effects(label, book$effects[[own]], in_block = FALSE))
    }
    if (!is.null(book$smooths[[own]])) {
      # `basis[1]`, or `sex[F], basis[1]` for the curve of a level; `free[1]` in its part without a penalty
      by <- book$smooths[[own]]$by
      place <- regexpr("(basis|free)\\[[0-9]+\\]$", label)
      kind <- ifelse(startsWith(substring(label, place), "free"), "unpenalized", "basis")
      number <- sub("^.*\\[([0-9]+)\\]$", "\\1", label)
      level <- if (is.null(by)) "" else substring(label, nchar(by) + 2L, place - 4L)
      return(ifelse(place < 0L, NA_character_, paste0(own, ":", kind, "[", number, ifelse(place > 1L, paste0(", ", level), ""), "]")))
    }
    return(paste0(own, ":", label))
  }
  path <- if (equation %in% book$read) equation else names(book$equations)[match(equation, book$equations)]
  every <- sub("^mu\\[[0-9]+\\]$", "mu", equation)
  if (is.na(path) && every != equation && "mu" %in% names(book$equations)) {
    path <- equation  # a comparison of `ordinal_distrib()` without an equation of its own
  }
  if (is.na(path)) {
    return(rep(NA_character_, length(label)))
  }
  if (term == "intercept") {
    return(paste0(path, ":(Intercept)"))
  }
  columns <- book$tables[[path]] %||% book$tables[[every]]
  at <- match(label, columns)
  paste0(path, ":", ifelse(is.na(at), label, names(columns)[at]))
}

# `g[a], x` is the effect of the column `x` in the level `a`; that of the constant is `g[a]`, or `g[a], 1` in a block.
paths_of_effects <- function(label, effects, in_block) {
  out <- rep(NA_character_, length(label))
  suffixes <- paste0(", ", effects$coordinates)
  if (!in_block) suffixes[effects$coordinates == "1"] <- ""
  from <- nchar(effects$grouping) + 2L
  for (k in order(nchar(suffixes), decreasing = TRUE)) {
    fits <- is.na(out) & endsWith(label, paste0("]", suffixes[k]))
    level <- substring(label[fits], from, nchar(label[fits]) - nchar(suffixes[k]) - 1L)
    out[fits] <- paste0(effects$paths[k], "[", level, "]")
  }
  out
}

# The correlations of all the pairs of effects of a term or of a block: `library` as in its tables, `path` in R.
effect_pairs <- function(owner, book) {
  e <- book$effects[[owner]]
  if (length(e$coordinates) < 2L) return(data.frame(library = character(0), path = character(0)))
  ours <- if (all(startsWith(e$paths, paste0(owner, ":")))) substring(e$paths, nchar(owner) + 2L) else e$coordinates
  pairs <- column_pairs(ours)
  data.frame(
    library = vapply(pairs, function(p) paste0("correlation(", e$coordinates[p[1L]], ", ", e$coordinates[p[2L]], ")"), ""),
    path = paste0(owner, ":", pair_names(ours))
  )
}

# By row of the table of the hyperparameters of the library: the path in R, whether it has an equation, and whether R has
# the precision where the library has the standard deviation. The tables leave out the rows with `equation`.
hyperparameter_paths <- function(table, book) {
  owner <- ifelse(nzchar(table$equation), book$terms[term_key(table$equation, table$term)], table$term)
  out <- data.frame(
    path = character(nrow(table)), equation = logical(nrow(table)), precision = logical(nrow(table)),
    # a coefficient of the equation of a hyperparameter, which has a row of its own
    coefficient = nzchar(table$of_term %||% character(nrow(table)))
  )
  for (i in seq_len(nrow(table))) {
    smooth <- if (!is.na(owner[i])) book$smooths[[owner[i]]]
    known <- if (!is.na(owner[i])) book$hyper_names[[owner[i]]]
    if (!is.null(smooth)) {
      out$path[i] <- paste0(owner[i], ":", smoothing_parameter(table$name[i], table$part[i], smooth))
      next
    }
    at <- match(without_spaces(table$name[i]), known$library)
    if (is.na(at) && length(known$library) > 0L) {
      # with one coordinate the library writes `sd[1]` for `sd`, and `sigma` for `1.sigma`
      bare <- function(x) sub("^.*\\.", "", without_index(x))
      at <- which(bare(known$library) == bare(table$name[i]))
      if (length(at) != 1L) at <- NA_integer_
    }
    if (is.na(at) && identical(table$state[i], "held")) {
      # one held by `fixed_distrib()`: it is part of the distrib, and the tables leave it out
      out$equation[i] <- TRUE
      next
    }
    if (length(at) == 0L || is.na(at)) {
      no_name("the hyperparameter `", table$name[i], "`, term `", table$term[i], "`, equation `", table$equation[i], "`,")
    }
    out[i, c("path", "equation", "precision")] <- known[at, c("path", "equation", "precision")]
    if (out$coefficient[i]) {
      out$path[i] <- paths_of_term(book$equations[[out$path[i]]], table$of_term[i], table$label[i], book)
      out$equation[i] <- FALSE
    }
  }
  # Where a number of a matrix has an equation, the matrix is not one, and the others keep the meaning of the numbers of the
  # library: a correlation given the first columns, or a number of the Cholesky factor of a covariance matrix or of a graph.
  indexed <- sub("^(correlation|covariance)\\[[0-9]+\\]$", "\\1", table$name)
  key <- paste(owner, table$part, indexed, sep = "\r")
  apart <- indexed != table$name & !out$coefficient & !out$equation & key %in% key[out$coefficient | out$equation]
  cholesky <- logical(nrow(table))
  for (i in which(apart)) {
    link <- with(book$hyper_names[[owner[i]]], link[match(out$path[i], path)])
    cholesky[i] <- indexed[i] == "covariance" || startsWith(link, "Cholesky scale")
    out$path[i] <- paste0(sub(", .*$", "", equation_title(gsub(", ", "\r", out$path[i], fixed = TRUE), link)), if (cholesky[i]) " (Cholesky scale)")
    out$path[i] <- gsub("\r", ", ", out$path[i], fixed = TRUE)
  }
  out$partial <- apart & !cholesky
  # the numbers of a graph with zeros in the inverse are not correlations
  scale <- !out$equation & !out$coefficient & without_index(table$name) == "precision_correlation"
  out$path[scale] <- paste(out$path[scale], "(Cholesky scale)")
  # one of the correlations of a pair among several, which the library estimates through other numbers
  out$covariance <- grepl("^covariance\\[[0-9]+\\]$", table$name) & !out$coefficient & !apart
  out$pair <- grepl("^correlation\\[[0-9]+\\]$", table$name) & !out$coefficient & !apart
  out
}

# The coefficients of the equations of hyperparameters, from the hyperparameters of a plan: their paths in R, and the
# parameter, the term and the label by which the library takes their values.
equation_places <- function(hyper, request) {
  book <- request$names
  of <- function(i, path) {
    linear <- request$data$linear[[path]]
    names <- setdiff(unlist(linear$names, use.names = FALSE), linear$left_out)
    label <- c("(Intercept)" = "intercept", book$tables[[path]])[names]
    label <- ifelse(is.na(label), names, label)
    data.frame(
      path = paste0(path, ":", names), parameter = hyper$equation[i], term = hyper$term[i],
      label = paste0(ifelse(nzchar(hyper$part[i]), paste0(hyper$part[i], ", "), ""), hyper$name[i], ": ", label)
    )
  }
  paths <- hyperparameter_paths(hyper, book)
  do.call(rbind, lapply(which(paths$equation & nzchar(hyper$equation_terms)), function(i) of(i, paths$path[i])))
}

# The hyperparameters of the library in the words of R: a table with `name`, `estimate`, `se`, `free_estimate`, `free_se`
# and `state`. One that has an equation is left out, and one that the library writes several times is told once.
hyperparameter_rows <- function(table, book) {
  paths <- hyperparameter_paths(table, book)
  out <- data.frame(
    name = paths$path, estimate = table$estimate, se = table$standard_error, free_estimate = table$free_estimate,
    free_se = table$free_standard_error, state = table$state
  )
  p <- paths$precision
  sd <- table$estimate[p]
  out$estimate[p] <- 1 / sd^2
  out$se[p] <- 2 * table$standard_error[p] / sd^3
  out$free_estimate[p] <- -2 * log(sd)
  out$free_se[p] <- 2 * table$standard_error[p] / sd
  out <- out[!paths$equation & !paths$coefficient & !duplicated(out$name), ]
  rownames(out) <- NULL
  out
}

# `lambda[2]` of the part `sex[F]` is `lambda[lat, F]`. A curve for each level may have one number for all.
smoothing_parameter <- function(name, part, smooth) {
  variable <- if (smooth$anisotropic) smooth$variables[as.integer(sub("^lambda\\[([0-9]+)\\]$", "\\1", name))]
  level <- if (nzchar(part)) substring(part, nchar(smooth$by) + 2L, nchar(part) - 1L)
  full <- if (length(c(variable, level)) > 0L) paste0("lambda[", paste(c(variable, level), collapse = ", "), "]") else "lambda"
  shorter <- if (smooth$anisotropic) paste0("lambda[", variable, "]") else "lambda"
  if (full %in% names(smooth$params)) full else shorter
}
