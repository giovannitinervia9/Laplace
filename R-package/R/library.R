# The compiled library. It is opened at the first use and never closed; its path and version are kept here.
library_state <- new.env(parent = emptyenv())

library_path <- function() {
  file <- if (.Platform$OS.type == "windows") "laplace_cpu.dll" else "liblaplace_cpu.so"
  chosen <- getOption("laplace.library")
  if (!is.null(chosen) && !(is.character(chosen) && length(chosen) == 1L && !is.na(chosen))) {
    stop_laplace(
      code = "invalid_value",
      sentence = "the option `laplace.library` must be the path of the compiled library.",
      where = "`options()`"
    )
  }
  path <- if (is.null(chosen)) system.file("library", file, package = "laplace") else path.expand(chosen)
  if (!nzchar(path) || !file.exists(path) || dir.exists(path)) {
    stop_laplace(
      code = "library_not_found",
      sentence = if (is.null(chosen)) {
        "the compiled library of Laplace is not in this package."
      } else {
        paste0("there is no file `", chosen, "`, which the option `laplace.library` gives.")
      },
      remedy = paste0("Give its path: `options(laplace.library = \"<folder>/", file, "\")`.")
    )
  }
  normalizePath(path)
}

need_library <- function() {
  if (is.null(library_state$version)) {
    path <- library_path()
    library_state$version <- opened_version(.Call(C_open_library, path), path)
    library_state$path <- path
  }
  invisible(library_state$version)
}

# The version of the library from the answer of C, or the error that the answer says.
opened_version <- function(answer, path) {
  if (answer[1L] == "opened") {
    return(answer[2L])
  }
  other_version <- "Install the package and the library of the same version."
  stop_laplace(
    code = "library_not_usable",
    sentence = paste0(
      "the file `", path, "` ",
      switch(
        answer[1L],
        not_a_library = paste0("cannot be opened as a library: ", answer[2L], "."),
        `function` = paste0("is not a library of Laplace that this package can use: it has no `", answer[2L], "()`."),
        interface = paste0("has version ", answer[2L], " of the interface, and this package needs version ", answer[3L], "."),
        device = "is the library for the graphics card, and here the one for the processor is needed."
      )
    ),
    remedy = if (answer[1L] %in% c("function", "interface")) other_version
  )
}

# ---------------------------------------------------------------- errors of the library

# What C gives back: a value, or the errors of the library, which become one R error.
from_library <- function(answer, where = NULL) {
  if (inherits(answer, "library_errors")) stop_library(answer, where) else answer
}

stop_library <- function(errors, where = NULL) {
  # too many equations and too many parameters are one fault, told once
  counted <- vapply(errors, function(e) toString(error_facts(e)$counted), "")
  if ("linear_predictors" %in% counted) errors <- errors[counted != "law_parameters"]
  errors <- lapply(errors, function(e) e[!vapply(e, function(v) identical(v, "") || identical(v, "{}") || identical(v, 0), logical(1L))])
  shown <- vapply(errors[seq_len(min(length(errors), 10L))], library_sentence, "")
  if (length(errors) > 1L) {
    shown <- paste0(seq_along(shown), ". ", gsub("\n", "\n   ", shown, fixed = TRUE))
    more <- length(errors) - length(shown)
    shown <- c(paste0(length(errors), " errors."), shown, if (more > 0L) paste0("and ", more, " more."))
  }
  text <- paste0(if (!is.null(where)) paste0(where, ": "), paste(shown, collapse = "\n  "))
  codes <- unique(vapply(errors, function(e) e$code, ""))
  stop(do.call(errorCondition, c(
    list(message = text, class = c(paste0("laplace_error_", codes), "laplace_error"), call = NULL, where = where),
    errors[[1L]],
    list(errors = errors)
  )))
}

# One error: where it is, unless the sentence says it already, what is wrong and what to do.
library_sentence <- function(e) {
  e <- in_words_of_r(e)
  place <- c(
    parameter = "equation of `%s`", term = "term `%s`", column = "column `%s`", level = "level `%s`", row = "row %s"
  )
  place <- unlist(lapply(names(place), function(part) {
    said <- if (part == "row") paste("row", format(e$row, scientific = FALSE)) else paste0("`", e[[part]], "`")
    if (!is.null(e[[part]]) && !grepl(said, e$sentence, fixed = TRUE)) sprintf(place[[part]], format(e[[part]], scientific = FALSE))
  }))
  ended <- function(text) if (grepl("[.?!]$", text)) text else paste0(text, ".")
  paste0(
    if (length(place)) paste0(paste(place, collapse = ", "), ": "),
    ended(e$sentence),
    if (!is.null(e$remedy)) paste0("\n  ", ended(e$remedy))
  )
}

# ---------------------------------------------------------------- questions to the library

# The laws that the library knows: a list of data frames.
library_catalogue <- function() {
  need_library()
  from_library(.Call(C_library_catalogue))
}

# Hands to the library the columns and the matrices of model_data(), to be checked; NULL when they are right.
check_library_data <- function(d, where = NULL) {
  need_library()
  from_library(.Call(C_check_data, lapply(d$columns, stored_as_double), lapply(d$matrices, stored_as_double)), where)
}

# A missing integer becomes a missing number, which the library knows; dimnames stay.
stored_as_double <- function(x) {
  if (is.factor(x) || inherits(x, "Matrix") || is.double(x)) return(x)
  storage.mode(x) <- "double"
  x
}

# Starts the library, once in a session, and gives its number of threads; 0 leaves the choice to the library.
start_library <- function(threads = 0L) {
  need_library()
  asked <- as.integer(threads)
  threads <- tryCatch(from_library(.Call(C_start_library, asked)), laplace_error_other_start = function(e) {
    # ponytail: the library cannot change it yet; the warning goes away by itself when it can
    running <- if (asked > 0L) tryCatch(from_library(.Call(C_start_library, 0L)), laplace_error = function(e) NULL)
    if (is.null(running)) stop(e)
    warning(warningCondition(
      paste0(
        "the fit goes on with ", running, " threads and not with ", asked,
        ": in this version the number of the first fit holds until R is restarted. The estimates do not depend on it."
      ),
      class = "laplace_warning"
    ))
    running
  })
  if (!isTRUE(library_state$started)) load_compiled_laws()
  library_state$started <- TRUE
  load_waiting_laws()
  threads
}

# The files of load_distribs() that the library does not have yet. A file that is refused is not tried again.
load_waiting_laws <- function() {
  while (length(library_state$waiting) > 0L) {
    file <- library_state$waiting[1L]
    library_state$waiting <- library_state$waiting[-1L]
    from_library(.Call(C_load_laws, file), "`load_distribs()`")
  }
}
