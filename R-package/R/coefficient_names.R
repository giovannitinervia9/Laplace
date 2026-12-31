#' Names of the quantities of a model
#'
#' Lists the names that can be used in `shared` and `fixed` of \code{\link{laplace_model}} and in `start` of
#' \code{\link{laplace}}.
#'
#' Each name is a path of what was written in the model, joined by `:`:
#' - `mu`: a whole equation, or `sigma[1]` for the equation of the first copy of a parameter.
#' - `mu:x`, `mu:(Intercept)`: a coefficient of the linear part.
#' - `mu:s(age)`: a whole term, identified by its label.
#' - `mu:s(age):lambda`, `mu:random(1 | id):sigma`: a hyperparameter (a parameter of the penalty) of a term.
#' - `mu:seg(t):psi[1]`: an equation inside a term, and `mu:seg(t):psi[1]:x` is a coefficient of that equation.
#' - `u:cor[mu:(Intercept), sigma:(Intercept)]`: a parameter of the block `u`, or `copula:nu` for a parameter of the copula of the responses.
#'
#' Spaces do not count.
#' A name without the index of a parameter stands for all copies of that parameter, so with two components `mu:x` stands
#' for `mu[1]:x` and `mu[2]:x`.
#'
#' A factor or a matrix has several coefficients whose names are known only when `data` is given, such as `mu:sexM`.
#' With `data`, those expanded names replace `mu:sex` in the output, and hyperparameters that depend on levels appear as
#' well, such as `mu:s(age, by = sex):lambda[F]` and `mu:random(1 + sex | id):sd[sexM]`.
#' These expanded names can be used in `shared` and `fixed` without passing `data`, and they are checked when the data
#' are read.
#' When `data` is given, the data are read as for a fit, so a missing value in a column that the model names is an error.
#'
#' @param model A model built by \code{\link{laplace_model}}.
#' @param data A data frame, or a named list of columns with the same number of rows, used to expand factor and matrix
#'   names, or `NULL`. If `NULL`, only the names that are known without data are returned. Missing values are refused.
#'
#' @return A character vector.
#' @seealso \code{\link{laplace_model}}, \code{\link{update.laplace_model}}, \code{\link{check_model}},
#'   \code{\link{laplace}}
#' @examples
#' m <- laplace_model(
#'   response = y,
#'   distrib = gaussian1_distrib(),
#'   formula = list(mu ~ 1 + x + s(age) + random(1 | id))
#' )
#' coefficient_names(model = m)
#'
#' d <- data.frame(y = c(1.2, 0.7, 2.5, 1.9), sex = factor(c("F", "M", "F", "M")))
#' m <- laplace_model(response = y, distrib = gaussian1_distrib(), formula = list(mu ~ 1 + sex))
#' coefficient_names(model = m, data = d)
#' @export
coefficient_names <- function(model, data = NULL) {
  exact_arguments("coefficient_names")
  where <- "`coefficient_names()`"
  check_required(missing(model), "model", where)
  check_object(model, model_class, "model", where, "laplace_model()")
  if (is.null(data)) {
    return(quantity_names(Filter(function(q) q$known, model_quantities(model))))
  }
  quantity_names(quantities_with_data(model_data(model, data, where)))
}

# The quantities of a model with its data, `made` by model_data(): one for each coefficient of a factor or of a matrix.
quantities_with_data <- function(made) {
  unlist(lapply(model_quantities(made$model), function(q) {
    if (q$kind != "coefficient") {
      return(list(q))
    }
    linear <- made$linear[[q$owner]]
    if (isTRUE(q$separate)) {
      # one for each comparison that has no equation of its own
      return(unlist(lapply(linear$names[[q$item]], function(item) {
        lapply(comparisons_of(made), function(k) {
          utils::modifyList(q, list(
            name = paste0("mu[", k, "]:", item), aliases = character(0), item = item, pattern = NULL,
            left_out = item %in% linear$left_out
          ))
        })
      }), recursive = FALSE))
    }
    lapply(linear$names[[q$item]], function(item) {
      nms <- paths_below(c(q$owner, q$prefixes), item)
      utils::modifyList(q, list(
        name = nms[1L], aliases = without_spaces(nms[-1L]), item = item, pattern = NULL, left_out = item %in% linear$left_out
      ))
    })
  }), recursive = FALSE)
}

# The comparisons of an ordinal response that follow the equation of `mu`.
comparisons_of <- function(made) {
  m <- made$model
  k <- seq_len(nlevels(made$columns[[as.character(m@response@values[[1L]]$expression)]]) - 1L)
  k[!(paste0("mu[", k, "]") %in% names(m@equations))]
}

without_spaces <- function(x) gsub(" ", "", x, fixed = TRUE)
without_index <- function(x) sub("\\[.*$", "", x)
# A name without what is in its brackets, which can hold others: `cor[mu[1]:x, mu[2]:x]`.
without_brackets <- function(x) gsub("\\[(?:[^][]++|(?R))*+\\]", "", x, perl = TRUE)
regex_text <- function(x) gsub("([][{}()+*^$|\\\\?.])", "\\\\\\1", x)

# The names made of one of `paths` and of a name below it.
paths_below <- function(paths, children) {
  unique(as.vector(t(outer(paths, unique(children), paste, sep = ":"))))
}

# Go through a model, or through an equation and all that is inside it, from the top down, and give back the changed
# object. `paths` has the name of an object and then the names without the indices of the parameters.
walk_model <- function(m, on_equation, on_term, on_block) {
  walk_all <- function(equations, prefix) {
    lapply(equations, function(eq) {
      nms <- c(eq@parameter, without_index(eq@parameter))
      walk_equation(eq, unique(paste0(prefix, nms)), on_equation, on_term)
    })
  }
  m@equations <- walk_all(m@equations, "")
  m@copula_equations <- walk_all(m@copula_equations, "copula:")
  m@blocks <- lapply(m@blocks, function(b) {
    b <- on_block(b, b$block)
    b$subformulas <- walk_all(b$subformulas, paste0(b$block, ":"))
    b
  })
  m
}

walk_equation <- function(eq, paths, on_equation, on_term) {
  eq <- on_equation(eq, paths)
  eq@terms <- lapply(eq@terms, function(tm) {
    own <- paths_below(paths, tm@label)
    tm <- on_term(tm, own)
    if (length(tm@values$subformulas) > 0L) {
      tm@values$subformulas <- lapply(tm@values$subformulas, function(sub_eq) {
        nms <- c(sub_eq@parameter, without_index(sub_eq@parameter))
        walk_equation(sub_eq, paths_below(own, nms), on_equation, on_term)
      })
    }
    tm
  })
  eq
}

whole_blocks <- function(m) Filter(function(b) isTRUE(b$whole), m@blocks)

# The parameters of the law of a term are in its block when the law is that of the block.
has_law_of_block <- function(tm, whole) {
  !is.null(tm@values$block) && (tm@kind == "penalized" || tm@values$block %in% names(whole))
}

# Whether a hyperparameter is an entry of a free covariance matrix, which the library estimates through its Cholesky factor.
is_covariance_entry <- function(name) startsWith(name, "covariance[")

# Why one number of a matrix is not held or shared without the others.
not_alone <- function(name, done) {
  paste0(
    if (startsWith(name, "cor")) "is one of the correlations of three columns or more" else "is one of the numbers of a matrix",
    ", which are estimated together, and it cannot be ", done, " alone."
  )
}

# What a column becomes when it is a factor or a matrix: `sexM`, `age:sexM`, `poly(x, 2)1`. Without spaces.
column_pattern <- function(column) {
  parts <- strsplit(without_spaces(column), ":", fixed = TRUE)[[1L]]
  paste0(regex_text(parts), "[^:]*", collapse = ":")
}

# What a user chose in a term or in an equation, as texts. The variable of a smooth is not among them.
term_choices <- function(tm, whole) {
  smooth <- tm@kind %in% c("s", "te")
  text <- if (smooth) paste0(tm@kind, "()", if (!is.null(tm@values$by)) paste0(", by = ", tm@values$by)) else tm@text
  v <- tm@values
  v$distrib_held <- term_distrib_held(tm)
  c(text, term_description(tm, whole), if (!has_law_of_block(tm, whole)) parameter_lines(v, 0L, whole))
}

equation_choices <- function(eq, whole) {
  c(paste(eq@columns, collapse = " + "), unlist(lapply(eq@terms, term_choices, whole = whole)))
}

# Everything in a model that has a name. Each quantity is a list with
#   name, aliases, prefixes  its name; the names that stand for it and for other copies; what precedes `item` in them
#   kind                     "equation", "term", "coefficient" or "hyperparameter"
#   owner, item              the name of the equation, term or block that holds it, and its name there
#   choices                  the texts that must be the same in two quantities that are one
#   pattern                  what its names look like when the data make it several, else NULL
#   known                    FALSE when only the data give its name
model_quantities <- function(m) {
  whole <- whole_blocks(m)
  out <- list()
  add <- function(paths, kind, item = "", choices = character(0), pattern = NULL, known = TRUE, ...) {
    nms <- if (nzchar(item)) paths_below(paths, c(item, if (kind == "hyperparameter") without_index(item))) else paths
    out[[length(out) + 1L]] <<- list(
      name = nms[1L], aliases = without_spaces(nms[-1L]), prefixes = without_spaces(paths), kind = kind,
      owner = paths[1L], item = item, choices = choices, pattern = pattern, known = known, ...
    )
  }
  add_hyperparameters <- function(v, paths, group) {
    nms <- setdiff(unique(c(names(v$params), names(v$hyper), names(v$path))), names(v$subformulas))
    for (nm in nms) {
      base <- without_index(nm)
      of_levels <- grepl("[...]", nm, fixed = TRUE)
      link <- if (nm %in% names(v$params)) v$params[[nm]] else v$level_links[[base]]
      domain <- if (is.null(v$domains[[nm]])) v$level_domains[[base]] else v$domains[[nm]]
      add(
        paths, "hyperparameter", nm,
        choices = c(group, base, if (is.null(link)) "" else link),
        pattern = if (of_levels || !is.null(v$by) || base %in% names(v$level_domains)) {
          paste0(regex_text(base), "\\[.+\\]")
        },
        known = !of_levels,
        domain = if (is.null(domain)) list(lower = 0, upper = Inf) else domain,
        held = if (nm %in% names(v$hyper)) v$hyper[[nm]],
        tries = if (nm %in% names(v$path)) c(v$path[[nm]], v$min_ratio, v$candidates)
      )
    }
  }
  walk_model(
    m,
    on_equation = function(eq, paths) {
      has_gas <- any(vapply(eq@terms, function(tm) tm@kind == "gas", logical(1)))
      add(paths, "equation", choices = equation_choices(eq, whole), columns = eq@columns, gas = has_gas)
      separate <- if (m@distrib@name == "ordinal" && paths[1L] == "mu") separate_columns(m@distrib, eq@columns)
      for (column in eq@columns) {
        add(
          paths, "coefficient", column,
          pattern = if (column != "(Intercept)") column_pattern(column), separate = column %in% separate
        )
      }
      eq
    },
    on_term = function(tm, paths) {
      if (!(tm@kind %in% c("offset", "reference"))) {
        law_of_block <- has_law_of_block(tm, whole)
        parameters <- if (!law_of_block) c(names(tm@values$params), names(tm@values$subformulas))
        add(paths, "term", choices = term_choices(tm, whole), parameters = parameters, gas = tm@kind == "gas")
        if (!law_of_block) {
          group <- if (tm@kind %in% c("s", "te")) "a smoothing parameter" else "a parameter of the distrib of a term"
          add_hyperparameters(tm@values, paths, group)
        }
      }
      tm
    },
    on_block = function(b, paths) {
      add_hyperparameters(b, paths, "a parameter of the distrib of a term")
      b
    }
  )
  out
}

quantity_names <- function(quantities) vapply(quantities, function(q) q$name, character(1))

check_quantity_names <- function(quantities, where) {
  nms <- quantity_names(quantities)
  twice <- anyDuplicated(without_spaces(nms))
  if (twice > 0L) {
    stop_laplace(
      code = "conflict",
      sentence = paste0("`", nms[twice], "` is the name of two quantities."),
      remedy = "Give one of the terms a different `label`.",
      where = where
    )
  }
}

# The quantities that a name stands for: the one with that name, else all the copies, else those that only the data tell.
find_quantities <- function(name, quantities, m, where, argument) {
  key <- without_spaces(name)
  found <- quantities[without_spaces(quantity_names(quantities)) == key]
  if (length(found) == 0L) {
    found <- Filter(function(q) key %in% q$aliases, quantities)
  }
  if (length(found) == 0L) {
    found <- Filter(Negate(is.null), lapply(quantities, quantity_with_data, name = name, key = key))
  }
  if (length(found) > 0L) {
    return(found)
  }
  held <- c(held_names(m@parameters), paste0("copula:", held_names(m@copula_parameters), recycle0 = TRUE))
  for (h in unique(without_spaces(c(held, without_index(held))))) {
    if (key == h || startsWith(key, paste0(h, ":"))) {
      stop_laplace("conflict", paste0("`", h, "` is held in the distrib."), where = where, argument = argument)
    }
  }
  near <- did_you_mean(name, quantity_names(quantities))
  stop_laplace(
    code = "unknown_name",
    sentence = paste0("`", argument, "`: there is no `", name, "` in the model."),
    remedy = paste0(
      if (!is.null(near)) paste0("Did you mean `", near, "`? "),
      "`coefficient_names(model = m)` lists the names of a model `m` written without `shared` and `fixed`."
    ),
    where = where,
    argument = argument
  )
}

quantity_with_data <- function(q, name, key) {
  if (is.null(q$pattern)) {
    return(NULL)
  }
  for (prefix in q$prefixes) {
    if (startsWith(key, paste0(prefix, ":"))) {
      item <- substring(key, nchar(prefix) + 2L)
      if (grepl(paste0("^", q$pattern, "$"), item)) {
        # the same part of the name as it was written, with its spaces
        letters_at <- which(strsplit(name, "", fixed = TRUE)[[1L]] != " ")
        q$item <- trimws(substring(name, letters_at[nchar(prefix) + 2L]))
        q$name <- paste0(q$owner, ":", q$item)
        q$known <- FALSE
        q["held"] <- list(NULL)
        return(q)
      }
    }
  }
  NULL
}

check_shared <- function(shared, where) {
  refuse <- function(sentence, remedy = NULL) {
    stop_laplace("invalid_value", sentence, remedy, where = where, argument = "shared")
  }
  if (is.character(shared)) {
    refuse(
      "`shared` must be a list with a vector of names for each quantity.",
      paste0("Write `shared = list(", paste(deparse(shared, width.cutoff = 500L), collapse = " "), ")`.")
    )
  }
  names_only <- function(v) is.character(v) && length(v) > 0L && !anyNA(v) && all(nzchar(v))
  if (!is.list(shared) || !all(vapply(shared, names_only, logical(1)))) {
    refuse("each element of `shared` must be a vector of names, `c(\"mu:x\", \"sigma:x\")`.")
  }
}

kind_text <- function(q) {
  switch(
    q$kind,
    equation = "a whole equation", term = "a whole term", coefficient = "a coefficient", hyperparameter = q$choices[1L]
  )
}

check_shareable <- function(q, where) {
  refuse <- function(...) stop_laplace("invalid_value", paste0(...), where = where, argument = "shared")
  if (isTRUE(q$gas)) {
    refuse("`", q$name, "` cannot be shared: a `gas()` belongs to the parameter of its equation.")
  }
  if (isTRUE(q$separate)) {
    refuse("`", q$name, "` is one number for each comparison and cannot be shared.")
  }
  if (q$kind == "hyperparameter" && (is_covariance_entry(q$item) || isTRUE(q$domain$together))) {
    refuse("`", q$name, "` ", not_alone(q$item, "shared"), " Share the whole term.")
  }
}

check_same_quantity <- function(a, b, where) {
  refuse <- function(...) stop_laplace("invalid_value", paste0(...), where = where, argument = "shared")
  if (a$kind != b$kind) {
    refuse("`", a$name, "` is ", kind_text(a), " and `", b$name, "` is ", kind_text(b), ": they cannot be shared.")
  }
  n <- max(length(a$choices), length(b$choices))
  differs <- which(!mapply(identical, a$choices[seq_len(n)], b$choices[seq_len(n)]))
  if (length(differs) == 0L) {
    return(invisible(NULL))
  }
  if (a$kind == "hyperparameter") {
    about <- function(q) paste0("`", q$choices[2L], "`, ", q$choices[1L], if (nzchar(q$choices[3L])) paste0(", ", q$choices[3L]))
    refuse("`", a$name, "` is ", about(a), ", and `", b$name, "` is ", about(b), ": they cannot be shared.")
  }
  shown <- function(q) if (is.na(q$choices[differs[1L]])) "nothing" else paste0("`", trimws(q$choices[differs[1L]]), "`")
  refuse("`", a$name, "` and `", b$name, "` are different: ", shown(a), " in the first, ", shown(b), " in the second.")
}

check_holdable <- function(q, value, m, where) {
  refuse <- function(code, sentence, remedy = NULL) {
    stop_laplace(code, paste0("`", q$name, "` ", sentence), remedy, where = where, argument = "fixed")
  }
  if (q$kind == "equation") {
    column <- if (length(q$columns) > 0L) q$columns[1L] else "(Intercept)"
    remedy <- paste0("Name one of its coefficients: `", q$name, ":", column, "`, on the scale of the link.")
    if (q$name %in% names(m@parameters) && identical(q$choices, "(Intercept)")) {
      remedy <- paste0(
        "Write `fixed_distrib(distrib = ..., values = c(", deparse(as.name(q$name), backtick = TRUE), " = ",
        format(value, digits = 15), "))`, or name `", q$name, ":(Intercept)`, on the scale of the link."
      )
    }
    refuse("invalid_value", "is a whole equation and cannot be held.", remedy)
  }
  if (q$kind == "term") {
    remedy <- if (length(q$parameters) > 0L) paste0("Name one of its coefficients: `", q$name, ":", q$parameters[1L], "`.")
    refuse("invalid_value", "is a whole term and cannot be held.", remedy)
  }
  if (isTRUE(q$separate)) {
    refuse("invalid_value", "has one value for each comparison of the categories and cannot be held.")
  }
  if (q$kind == "hyperparameter") {
    if (is_covariance_entry(q$item) || isTRUE(q$domain$together)) {
      refuse("invalid_value", not_alone(q$item, "held"))
    }
    if (!is.null(q$held)) {
      refuse("conflict", "is already held in `hyper`.")
    }
    check_domain(q$name, value, q$domain$lower, q$domain$upper, where)
  }
}

# Writes `shared` and `fixed` in the equations, terms and blocks that hold the quantities they name.
apply_shared_and_fixed <- function(m, shared, fixed, where) {
  quantities <- model_quantities(m)
  check_quantity_names(quantities, where)
  if (length(shared) == 0L && length(fixed) == 0L) {
    return(m)
  }
  in_order <- function(members) {
    at <- match(vapply(members, function(q) q$owner, character(1)), quantity_names(quantities))
    own <- match(quantity_names(members), quantity_names(quantities))
    members[order(ifelse(is.na(own), at + 0.5, own))]
  }
  one_each <- function(members) members[!duplicated(quantity_names(members))]

  # the equations and terms that are another one: a name inside them is that of the other
  same <- character(0)
  redirect <- function(q) {
    repeat {
      inside <- names(same)[vapply(names(same), function(s) q$name == s || startsWith(q$name, paste0(s, ":")), logical(1))]
      if (length(inside) == 0L) {
        return(q)
      }
      to <- same[[inside[1L]]]
      moved <- function(x) if (startsWith(x, inside[1L])) paste0(to, substring(x, nchar(inside[1L]) + 1L)) else x
      at <- match(moved(q$name), quantity_names(quantities))
      if (is.na(at)) {
        q$name <- moved(q$name)
        q$owner <- moved(q$owner)
      } else {
        q <- quantities[[at]]
      }
    }
  }

  groups <- list()
  if (!is.null(shared)) {
    check_shared(shared, where)
    groups <- lapply(shared, function(nms) {
      one_each(unlist(lapply(nms, find_quantities, quantities = quantities, m = m, where = where, argument = "shared"),
                      recursive = FALSE))
    })
    seen <- character(0)
    for (g in groups) {
      lapply(g, check_shareable, where = where)
      again <- intersect(quantity_names(g), seen)
      if (length(again) > 0L) {
        stop_laplace(
          "conflict", paste0("`", again[1L], "` is in two vectors of `shared`."), "Write them as one vector.",
          where = where, argument = "shared"
        )
      }
      seen <- c(seen, quantity_names(g))
      lapply(g[-1L], check_same_quantity, a = g[[1L]], where = where)
    }
    level <- match(vapply(groups, function(g) g[[1L]]$kind, character(1)), c("equation", "term"), nomatch = 3L)
    groups <- groups[order(level)]
    for (i in seq_along(groups)) {
      first <- groups[[i]][[1L]]$name
      groups[[i]] <- in_order(one_each(lapply(groups[[i]], redirect)))
      if (length(groups[[i]]) < 2L) {
        stop_laplace(
          "invalid_value", paste0("`", first, "` is one quantity only: there is nothing to share it with."),
          where = where, argument = "shared"
        )
      }
      if (groups[[i]][[1L]]$kind %in% c("equation", "term")) {
        same[quantity_names(groups[[i]][-1L])] <- groups[[i]][[1L]]$name
      }
    }
  }

  # what is written in the model: a list of quantities, each with its `value` or with the name in `equal`
  written <- list()
  if (!is.null(fixed)) {
    fixed <- check_values(fixed, "fixed", where)
    for (nm in names(fixed)) {
      for (q in find_quantities(nm, quantities, m, where, "fixed")) {
        check_holdable(q, fixed[[nm]], m, where)
        q <- redirect(q)
        if (!is.null(written[[q$name]])) {
          stop_laplace("conflict", paste0("`", q$name, "` is held twice in `fixed`."), where = where, argument = "fixed")
        }
        q$value <- fixed[[nm]]
        written[[q$name]] <- q
      }
    }
  }
  for (g in Filter(function(g) g[[1L]]$kind %in% c("coefficient", "hyperparameter"), groups)) {
    values <- lapply(g, function(q) if (is.null(written[[q$name]])) q$held else written[[q$name]]$value)
    held <- which(!vapply(values, is.null, logical(1)))
    if (length(unique(values[held])) > 1L) {
      stop_laplace(
        "conflict",
        paste0(quoted(quantity_names(g)[held]), " are one quantity and are held at two values."),
        where = where, argument = "shared"
      )
    }
    if (length(held) == 0L && length(unique(lapply(g, function(q) q$tries))) > 1L) {
      stop_laplace(
        "invalid_value",
        paste0(quoted(quantity_names(g)), " are shared and must have the same values to try."),
        where = where, argument = "shared"
      )
    }
    for (q in if (length(held) > 0L) g else g[-1L]) {
      if (length(held) > 0L) q$value <- values[[held[1L]]] else q$equal <- g[[1L]]$name
      written[[q$name]] <- q
    }
  }

  of <- function(owner) Filter(function(q) q$owner == owner, written)
  write_hyper <- function(v, owner) {
    for (q in of(owner)) {
      if (is.null(q$equal)) v$hyper[[q$item]] <- q$value else v$equal[[q$item]] <- q$equal
    }
    v$path <- v$path[setdiff(names(v$path), names(v$hyper))]
    v
  }
  walk_model(
    m,
    on_equation = function(eq, paths) {
      for (q in of(paths[1L])) {
        if (is.null(q$equal)) eq@held[[q$item]] <- q$value else eq@equal[[q$item]] <- q$equal
      }
      if (paths[1L] %in% names(same)) eq@same_as <- same[[paths[1L]]]
      eq
    },
    on_term = function(tm, paths) {
      tm@values <- write_hyper(tm@values, paths[1L])
      if (paths[1L] %in% names(same)) tm@values$same_as <- same[[paths[1L]]]
      tm
    },
    on_block = function(b, paths) write_hyper(b, paths[1L])
  )
}
