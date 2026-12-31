# A line breaks neither around `=` nor inside brackets, unless the word would pass 60 characters.
wrap_line <- function(txt, indent) {
  chars <- strsplit(gsub(" = ", "\u00a0=\u00a0", txt, fixed = TRUE), "", fixed = TRUE)[[1L]]
  depth <- cumsum(chars %in% c("(", "[")) - cumsum(chars %in% c(")", "]"))
  word <- cumsum(chars == " " & depth == 0L)
  words <- vapply(split(chars, word), paste, character(1), collapse = "")
  words <- sub("^ ", "", words)
  short <- nchar(words) <= 60L
  words[short] <- gsub(" ", "\u00a0", words[short], fixed = TRUE)
  lines <- strwrap(paste(words, collapse = " "), width = 80L, indent = indent, exdent = indent + 4L)
  gsub("\u00a0", " ", lines, fixed = TRUE)
}

format_size_suffix <- function(size) {
  if (is.null(size)) {
    return("")
  }
  if (is.list(size)) {
    paste0(", size = `", as.character(size$expression), "`")
  } else {
    paste0(", size = ", format(size, digits = 15))
  }
}

# `gaussian1 distrib`, or `log of gamma1 distrib` for a transformed one.
effect_law_text <- function(d) {
  map <- d@values$transformer
  paste0(if (!is.null(map)) paste0(sub("()", "", sub("_transform(", "(", call_text(map), fixed = TRUE), fixed = TRUE), " of "), d@name, " distrib")
}

named_numbers <- function(x) {
  vals <- vapply(x, function(v) format(v, digits = 15), character(1))
  paste0(names(x), " = ", vals, collapse = ", ")
}

distrib_held_values <- function(d) {
  if (is.null(d) || S7::S7_inherits(d, copula_class) || length(d@held) == 0L) {
    return(numeric(0))
  }
  loc <- if (is_vector_distrib(d)) "mu" else univariate_laws[[d@name]]$location
  ord <- c(intersect(loc, names(d@held)), setdiff(names(d@held), loc))
  d@held[ord]
}

term_distrib_held <- function(tm) {
  if (tm@kind == "random" && tm@values$distrib_mode == "list") {
    dlist <- tm@values$distrib
    cols <- tm@values$columns
    if (length(dlist) == 1L && length(cols) == 1L) {
      return(distrib_held_values(dlist[[1L]]))
    }
    use_cols <- length(dlist) == length(cols)
    out <- numeric(0)
    for (j in seq_along(dlist)) {
      hv <- distrib_held_values(dlist[[j]])
      if (length(hv) > 0L) {
        tag <- if (use_cols) cols[j] else as.character(j)
        names(hv) <- paste0(names(hv), "[", tag, "]")
        out <- c(out, hv)
      }
    }
    return(out)
  }
  distrib_held_values(tm@values$distrib)
}

parameter_lines <- function(v, indent, whole, after = "") {
  lines <- character(0)
  for (nm in names(v$distrib_held)) {
    lines <- c(lines, wrap_line(paste0(nm, " = ", format(v$distrib_held[[nm]], digits = 15)), indent))
  }
  order <- names(v$params)
  if (is.null(order)) {
    order <- character(0)
  }
  extra <- setdiff(c(names(v$hyper), names(v$equal), names(v$subformulas)), order)
  for (nm in extra) {
    base <- sub("\\[.*$", "", nm)
    idx <- which(sub("\\[.*$", "", order) == base)
    order <- if (length(idx) == 0L) c(order, nm) else append(order, nm, after = idx[length(idx)])
  }
  # the start of a gas() is among its arguments: its equation says more only when it has terms
  if (!is.null(v$subformulas$init) && length(v$subformulas$init@terms) == 0L) order <- setdiff(order, "init")
  sub_names <- names(v$subformulas)
  for (nm in order) {
    if (nm %in% names(v$hyper)) {
      lines <- c(lines, wrap_line(paste0(nm, " = ", format(v$hyper[[nm]], digits = 15)), indent))
    } else if (nm %in% names(v$equal)) {
      lines <- c(lines, wrap_line(paste0(nm, " = ", v$equal[[nm]]), indent))
    } else if (nm %in% names(v$path)) {
      lines <- c(lines, wrap_line(paste0(nm, " = one of ", format(v$path[[nm]], digits = 15), " values"), indent))
    } else if (nm %in% sub_names) {
      lines <- c(lines, equation_lines(v$subformulas[[nm]], indent, whole))
    } else {
      lnk <- v$params[[nm]]
      lines <- c(lines, wrap_line(paste0(equation_title(nm, lnk, " ~ 1"), after), indent))
    }
  }
  lines
}

# The coefficients of an equation that are held or are those of another one, in the order of its columns.
coefficient_lines <- function(eq, indent) {
  texts <- c(vapply(eq@held, format, character(1), digits = 15), unlist(eq@equal))
  column_of <- function(nm) {
    if (nm %in% eq@columns) {
      return(match(nm, eq@columns))
    }
    which(vapply(eq@columns, function(col) grepl(paste0("^", column_pattern(col), "$"), without_spaces(nm)), logical(1)))[1L]
  }
  at <- vapply(names(texts), column_of, numeric(1))
  unlist(lapply(order(at), function(i) wrap_line(paste0(names(texts)[i], " = ", texts[i]), indent)))
}

equation_lines <- function(eq, indent, whole) {
  if (length(eq@same_as) > 0L) {
    return(wrap_line(equation_title(eq@parameter, eq@link, paste0(" ~ predictor_of(", eq@same_as, ")")), indent))
  }
  has_int <- "(Intercept)" %in% eq@columns
  slopes <- unlist(lapply(eq@terms, slope_column))
  other_cols <- setdiff(eq@columns, c("(Intercept)", slopes))
  term_texts <- vapply(eq@terms, function(tm) tm@text, character(1))
  rhs <- paste(c(if (has_int) "1" else "0", other_cols, term_texts), collapse = " + ")
  lines <- c(wrap_line(equation_title(eq@parameter, eq@link, paste(" ~", rhs)), indent), coefficient_lines(eq, indent + 2L))
  for (tm in eq@terms) {
    lines <- c(lines, term_lines(tm, indent + 2L, whole, eq@parameter))
  }
  lines
}

describe_s <- function(tm) {
  call_text(tm@values$smooths[[1L]])
}

describe_te <- function(tm) {
  txts <- vapply(tm@values$variables, function(v) call_text(tm@values$smooths[[v]]), character(1))
  if (length(unique(txts)) == 1L) {
    paste0(txts[1L], " for each variable")
  } else {
    paste0(txts, " for `", tm@values$variables, "`")
  }
}

smooth_after <- function(tm) {
  if (is.null(tm@values$by)) {
    ""
  } else if (tm@values$shared_hyper) {
    paste0(", one for all the levels of `", tm@values$by, "`")
  } else {
    paste0(", one for each level if `", tm@values$by, "` is a factor")
  }
}

describe_random <- function(tm, whole) {
  if (!is.null(tm@values$block) && tm@values$block %in% names(whole)) {
    return(paste0("in block `", tm@values$block, "`"))
  }
  d <- tm@values$distrib
  c(
    laws_of_effects(tm), if (tm@values$distrib_mode == "vector") call_text(d@matrix[[1L]]),
    if (!is.null(tm@values$block)) paste0("in block `", tm@values$block, "`")
  )
}

# The names of the distribs of the effects of a random() term.
laws_of_effects <- function(tm) {
  mode <- tm@values$distrib_mode
  if (mode == "univariate") {
    each <- if (length(tm@values$columns) > 1L) " for each column" else ""
    paste0(effect_law_text(tm@values$distrib), each)
  } else if (mode == "list") {
    dlist <- tm@values$distrib
    cols <- tm@values$columns
    use_cols <- length(dlist) == length(cols)
    vapply(
      seq_along(dlist),
      function(j) {
        lbl <- if (use_cols) paste0("`", cols[j], "`") else paste0("column ", j)
        paste0(effect_law_text(dlist[[j]]), " for ", lbl)
      },
      character(1)
    )
  } else {
    paste0(tm@values$distrib@name, " distrib")
  }
}

describe_penalized <- function(tm) {
  if (!is.null(tm@values$block)) {
    return(paste0("in block `", tm@values$block, "`"))
  }
  d <- tm@values$distrib
  c(
    if (!is.null(d)) {
      c(paste0(d@name, " distrib"), if (is_vector_distrib(d)) call_text(d@matrix[[1L]]))
    } else if (tm@values$fn %in% c("scad", "mcp")) {
      paste0(tm@values$fn, " penalty")
    },
    if (!is.null(tm@values$groups)) paste0(length(unique(tm@values$groups)), " groups of columns"),
    if (isTRUE(tm@values$standardize)) "standardized columns",
    if (!is.null(tm@values$penalty_weights)) "penalty weights given",
    if (tm@values$diff > 0) paste0("on the differences of order ", format(tm@values$diff))
  )
}

describe_nl <- function(tm) {
  head_txt <- if (!is.null(tm@values$fn)) {
    expr_text(tm@values$fn)
  } else {
    cv <- tm@values$curve
    paste0(cv$name, "(", paste0(names(cv$data), " = ", cv$data, collapse = ", "), ")")
  }
  c(
    head_txt,
    if (length(tm@values$data) > 0L) paste0("data ", paste0("`", tm@values$data, "`", collapse = ", ")),
    if (length(tm@values$start) > 0L) paste0("starting at ", named_numbers(tm@values$start))
  )
}

describe_break_points <- function(tm) {
  k <- tm@values$npsi
  bp_txt <- if (k == 1) "1 break-point" else paste0(format(k), " break-points")
  if (isTRUE(tm@values$linear)) {
    bp_txt <- paste0(bp_txt, if (k == 1) ", and the slope before it" else ", and the slope before the first")
  }
  pvals <- if (!is.null(tm@values$psi)) {
    vapply(tm@values$psi, function(v) format(v, digits = 15), character(1))
  }
  c(bp_txt, if (!is.null(pvals)) paste0("starting at ", paste(pvals, collapse = ", ")))
}

describe_gas <- function(tm) {
  c(
    paste0("p = ", format(tm@values$p)),
    paste0("q = ", format(tm@values$q)),
    if (length(tm@values$p_cross) > 0L) paste0("p_cross = c(", named_numbers(tm@values$p_cross), ")"),
    if (length(tm@values$q_cross) > 0L) paste0("q_cross = c(", named_numbers(tm@values$q_cross), ")"),
    paste0("scaling = ", format(tm@values$scaling, digits = 15)),
    if (!is.null(tm@values$by)) paste0("by = `", tm@values$by, "`"),
    if (!is.null(tm@values$time)) paste0("time = `", tm@values$time, "`"),
    paste0("init = ", call_text(tm@values$init))
  )
}

term_description <- function(tm, whole) {
  pieces <- switch(
    tm@kind,
    s = describe_s(tm),
    te = describe_te(tm),
    random = describe_random(tm, whole),
    penalized = describe_penalized(tm),
    nl = describe_nl(tm),
    break_points = describe_break_points(tm),
    gas = describe_gas(tm),
    NULL
  )
  if (is.null(pieces)) NULL else paste(pieces, collapse = ", ")
}

term_lines <- function(tm, indent, whole, root) {
  what <- term_description(tm, whole)
  if (is.null(what)) {
    return(character(0))
  }
  name <- if (identical(tm@label, tm@text)) tm@text else paste0(tm@text, ", label = \"", tm@label, "\"")
  if (!is.null(tm@values$same_as)) {
    return(wrap_line(paste0(name, " = ", tm@values$same_as), indent))
  }
  hdr <- paste0(name, ": ", what)
  lines <- wrap_line(hdr, indent)
  if (has_law_of_block(tm, whole)) {
    if (tm@kind != "random") return(lines)
    b <- whole[[tm@values$block]]
    sizes <- sizes_of_term(b, names(b$params), root, tm@values$columns)
    return(c(lines, parameter_lines(block_part(b, names(sizes), sizes), indent + 2L, whole)))
  }
  v <- tm@values
  v$distrib_held <- term_distrib_held(tm)
  after <- if (tm@kind %in% c("s", "te")) smooth_after(tm) else ""
  c(lines, parameter_lines(v, indent + 2L, whole, after = after))
}

# What a block joins: the effects of a grouping or the coefficients of some columns.
block_title <- function(b) {
  what <- if (b$kind == "random") paste0("random effects of `", b$grouping, "`") else paste0("coefficients of `", b$expr, "`")
  paste0(what, " (block `", b$block, "`)")
}

# Of the parameters `names` of a block with a law of its own, the `sd` or `scale` of the effects in the equation `root`, of
# the term with `columns` when it is given: by their names, what they are called below the term, `scale[x]`, or `scale` when it has one column.
sizes_of_term <- function(b, names, root, columns = NULL) {
  inside <- function(nm) sub("^(sd|scale)\\[(.*)\\]$", "\\2", nm)
  sizes <- names[isTRUE(b$whole) & b$kind == "random" & grepl("^(sd|scale)\\[", names)]
  owner <- vapply(inside(sizes), function(x) {
    of <- b$roots[startsWith(x, paste0(b$roots, ":"))]
    if (length(of) == 0L) "" else of[which.max(nchar(of))]
  }, "")
  sizes <- sizes[owner == root]
  column <- substring(inside(sizes), nchar(root) + 2L)
  if (!is.null(columns)) {
    sizes <- sizes[column %in% columns]
    column <- column[column %in% columns]
  }
  short <- if (length(sizes) == 1L) without_index(sizes) else paste0(without_index(sizes), "[", column, "]", recycle0 = TRUE)
  stats::setNames(short, sizes)
}

# A block with the parameters `keep` alone, called `as`.
block_part <- function(b, keep, as = stats::setNames(keep, keep)) {
  for (field in c("params", "hyper", "equal", "path", "subformulas")) {
    if (length(b[[field]]) == 0L) next
    x <- b[[field]][names(b[[field]]) %in% keep]
    names(x) <- as[names(x)]
    b[[field]] <- x
  }
  b$subformulas <- Map(function(eq, nm) {
    eq@parameter <- nm
    eq
  }, b$subformulas, names(b$subformulas))
  b$distrib_held <- NULL
  b
}

block_lines <- function(blk, whole, roots) {
  if (blk$kind == "random") {
    law_parts <- if (S7::S7_inherits(blk$distrib, copula_class)) {
      c(blk$distrib@name, call_text(blk$distrib@values$correlation))
    } else {
      c(paste0(blk$distrib@name, " distrib"), call_text(blk$distrib@matrix[[1L]]))
    }
    hdr <- paste0(
      block_title(blk), ": ",
      paste(c(law_parts, paste0("for ", paste(blk$columns, collapse = ", "))), collapse = ", ")
    )
    # the sizes of the effects are below their terms
    all <- names(blk$params)
    v <- block_part(blk, setdiff(all, unlist(lapply(roots, function(r) names(sizes_of_term(blk, all, r))))))
    v$distrib_held <- distrib_held_values(blk$distrib)
    return(c(wrap_line(hdr, 0L), parameter_lines(v, 2L, whole)))
  }

  body <- if (blk$kind == "penalized") {
    c(paste0(blk$distrib@name, " distrib"), call_text(blk$distrib@matrix[[1L]]))
  } else if (is.null(blk$groups)) {
    "group_lasso, a group is one column in all the equations"
  } else {
    "group_lasso, a group is a group of columns in all the equations"
  }
  hdr <- paste0(
    block_title(blk), ": ",
    paste(c(body, paste0("for ", paste(blk$equations, collapse = ", "))), collapse = ", ")
  )
  v <- blk
  v$distrib_held <- if (blk$kind == "penalized") distrib_held_values(blk$distrib) else numeric(0)
  c(wrap_line(hdr, 0L), parameter_lines(v, 2L, whole))
}

distrib_text <- function(distrib) {
  v <- distrib@values
  with <- function(name, ...) paste0(distrib_text(v$distrib), ", ", name, " with ", paste(c(...), collapse = ", "))
  number <- function(name) if (!is.null(v[[name]])) paste0(name, " = ", format(v[[name]], digits = 15))
  several <- function(what, count, ...) {
    paste(c(paste0(what, " of ", count, " ", sub(" distrib", " distribs", distrib_text(v$distrib), fixed = TRUE)), ...), collapse = ", ")
  }
  column <- function(name) if (!is.null(v[[name]])) paste0(name, " = `", as.character(v[[name]]$expression), "`")
  switch(
    distrib@name,
    transformed = with("transformed", call_text(v$transformer)),
    truncated = with("truncated", number("lower"), number("upper")),
    inflated = ,
    adjusted = paste0(distrib_text(v$distrib), " ", distrib@name, " at ", points_text(v$at)),
    mixture = several("mixture", v$components, column("by")),
    hidden_markov = several("hidden Markov chain", v$states, column("by"), column("time"), paste0("init = ", v$init@name, "()")),
    multinomial = ,
    dirichlet = paste(c(paste0(distrib@name, " distrib"), column("reference")), collapse = ", "),
    ordinal = paste0(
      "ordinal distrib, ", call_text(v$ordlink), ", parallel = ", expr_text(v$parallel), ", reverse = ", v$reverse
    ),
    paste0(distrib@name, " distrib", format_size_suffix(distrib@size))
  )
}

# The line below a distrib of several responses, or of one made from it, with the structure of its matrix.
structure_line <- function(d) {
  while (!is.null(d@values$distrib)) d <- d@values$distrib
  if (is_vector_distrib(d)) wrap_line(paste0(names(d@matrix)[1L], " matrix structure: ", call_text(d@matrix[[1L]])), 4L)
}

points_text <- function(at) {
  values <- vapply(at, format, character(1), digits = 15)
  if (!is.null(names(at))) {
    values <- paste0(names(at), " = ", values)
  }
  paste0("(", paste(values, collapse = ", "), ")")
}

# The response, and below it its distrib.
model_title <- function(x, what = "Laplace model of ") {
  d <- x@distrib
  columns <- response_columns(x@response)
  law <- if (S7::S7_inherits(d, copula_class)) {
    margins <- vapply(d@values$margins, distrib_text, character(1))
    paste0(sub("_copula", " copula", d@name, fixed = TRUE), " of ", paste0(margins, " for `", columns, "`", collapse = ", "))
  } else {
    if (d@name %in% c("multinomial", "dirichlet")) {
      d@values$reference <- list(expression = as.name(reference_category(d, columns)))
    }
    distrib_text(d)
  }
  c(
    wrap_line(paste0(what, response_text(x@response)), 0L), wrap_line(law, 0L),
    if (S7::S7_inherits(d, copula_class)) {
      wrap_line(paste("correlation matrix structure:", call_text(d@values$correlation)), 4L)
    } else {
      structure_line(d)
    }
  )
}

# A free coordinate is held on its own scale, not on that of the probability it stands for: the line says so.
held_text <- function(name, entry) {
  equation_title(name, if (entry$free) entry$link else "", paste(" =", format(entry$held, digits = 15)))
}

# A line for each parameter of a table, with its terms under it.
table_lines <- function(table, equations, indent, whole) {
  lapply(
    names(table),
    function(p) {
      if (!is.null(table[[p]]$held)) {
        return(wrap_line(held_text(p, table[[p]]), indent))
      }
      eq <- equations[[p]]
      if (grepl(" of P(", eq@link, fixed = TRUE) && nzchar(table[[p]]$meaning)) {
        eq@link <- paste0(eq@link, ", ", table[[p]]$meaning)  # an ordered response: what the comparisons share
      }
      equation_lines(eq, indent, whole)
    }
  )
}

format_model <- function(x) {
  lines <- model_title(x)
  whole <- whole_blocks(x)
  # those of a copula come after those of its margins, whose names have the response in brackets
  table <- c(x@parameters, x@copula_parameters)
  bases <- vapply(table, function(e) e$base, character(1))
  parameters <- table_lines(table, c(x@equations, x@copula_equations), 0L, whole)
  for (i in seq_along(parameters)) {
    new_base <- i == 1L || bases[[i]] != bases[[i - 1L]]
    lines <- c(lines, if (new_base) "", parameters[[i]])
  }

  for (blk in x@blocks) {
    lines <- c(lines, "", block_lines(blk, whole, names(x@equations)))
  }

  if (length(x@contrasts) > 0L) {
    lines <- c(lines, "", wrap_line(paste0("Contrasts given for: ", paste(names(x@contrasts), collapse = ", ")), 0L))
  }

  lines
}

S7::method(print, model_class) <- function(x, ...) {
  cat(format_model(x), sep = "\n")
  invisible(x)
}

S7::method(print, link_class) <- function(x, ...) {
  cat(paste0("<", link_text(x), ">"), sep = "\n")
  invisible(x)
}

S7::method(print, smoother_class) <- function(x, ...) {
  cat(paste0("<", call_text(x), ">"), sep = "\n")
  invisible(x)
}

S7::method(print, structure_class) <- function(x, ...) {
  cat(paste0("<", call_text(x), ">"), sep = "\n")
  invisible(x)
}

S7::method(print, copula_class) <- function(x, ...) {
  cat(paste0("<", copula_text(x), ">"), sep = "\n")
  invisible(x)
}

S7::method(print, init_class) <- function(x, ...) {
  cat(paste0("<", call_text(x), ">"), sep = "\n")
  invisible(x)
}

S7::method(print, option_class) <- function(x, ...) {
  cat(paste0("<", call_text(x), ">"), sep = "\n")
  invisible(x)
}

S7::method(print, block_class) <- function(x, ...) {
  cat(paste0("<", block_text(x), ">"), sep = "\n")
  invisible(x)
}

S7::method(print, transformer_class) <- function(x, ...) {
  cat(paste0("<", call_text(x), ">"), sep = "\n")
  invisible(x)
}

S7::method(print, ordlink_class) <- function(x, ...) {
  cat(paste0("<", call_text(x), ">"), sep = "\n")
  invisible(x)
}

S7::method(print, response_class) <- function(x, ...) {
  cat(paste0("<", call_text(x), ">"), sep = "\n")
  invisible(x)
}

S7::method(print, distrib_class) <- function(x, ...) {
  cat(format_distrib(x), sep = "\n")
  invisible(x)
}

format_distrib <- function(x) {
  if (is_vector_distrib(x)) {
    links <- vapply(
      names(x@links),
      function(p) {
        if (p %in% names(x@held)) {
          return(paste0("= ", format(x@held[[p]], digits = 15)))
        }
        lnk <- x@links[[p]]
        if (!is.list(lnk)) {
          return(link_text(lnk))
        }
        others <- if (p == "mu") identity_link() else log_link()
        paste0(
          paste0(vapply(lnk, link_text, character(1)), " for `", names(lnk), "`", collapse = ", "),
          ", ", link_text(others), " for the others"
        )
      },
      character(1)
    )
    matrix_line <- paste0("  ", names(x@matrix)[1L], " = ", call_text(x@matrix[[1L]]))
    return(c(paste0(x@name, " distrib"), aligned_rows(names(links), links), matrix_line))
  }
  table <- if (has_several_responses(x)) category_parameters(x) else distrib_parameters(x)
  links <- vapply(
    table,
    function(e) if (is.null(e$held)) e$link else trimws(held_text("", e)),
    character(1)
  )
  c(wrap_line(distrib_text(x), 0L), structure_line(x), aligned_rows(names(table), links, vapply(table, function(e) e$meaning, character(1))))
}

aligned_rows <- function(first, second, third = NULL) {
  if (is.null(third)) {
    return(sprintf("  %-*s  %s", max(nchar(first)), first, second))
  }
  sprintf("  %-*s  %-*s  %s", max(nchar(first)), first, max(nchar(second)), second, third)
}

# Of `multinomial` and `dirichlet` alone, when the categories are not known.
category_parameters <- function(distrib) {
  reference <- as.character(distrib@values$reference$expression)
  shares <- distrib@name == "dirichlet"
  mu <- described_parameter(
    "mu", ratio_to_reference(reference), -Inf, Inf,
    meaning = if (shares) "mean share of a category" else "probability of a category", free = TRUE
  )
  phi <- if (shares) list(described_parameter("phi", link_text(distrib@links$phi), 0, Inf, meaning = "precision"))
  with_held(name_entries(c(list(mu), phi)), distrib@held)
}
